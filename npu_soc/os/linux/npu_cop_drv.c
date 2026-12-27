// SPDX-License-Identifier: GPL-2.0-only OR Apache-2.0
/*
 * Linux driver of the NPU coprocessor (npu_soc/rtl/cop/npu_cop.v).
 *
 * The kernel part is small: it gives out DMA memory, rings the doorbell and waits for the interrupt. Command lists are written by the user-space
 * driver (sw/npu_cop.c). A list cannot reach other memory: its addresses are region + offset, only this driver sets the regions, and the hardware
 * checks every transfer against them.
 */
#include <linux/clk.h>
#include <linux/completion.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/iopoll.h>
#include <linux/ktime.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/property.h>
#include <linux/uaccess.h>
#include "npu_cop_uapi.h"

enum { ID = 0x00, CONFIG = 0x04, STATUS = 0x08, IRQ_ENABLE = 0x0c, IRQ_STATUS = 0x10, LIST_LO = 0x18, LIST_HI = 0x1c, DOORBELL = 0x20, COUNT = 0x24,
       CYCLES = 0x28, CONFIG2 = 0x38, VERSION = 0x3c, REGION = 0x40, AXI = 0x80 };
enum { REGIONS = 4, BUSY = 15, IRQ_DONE = 1, IRQ_ERROR = 4, MAGIC = 0x4e505543, INTERFACE = 2 };
#define MAX_BUFFER	SZ_1G
#define MAX_WAIT_US	10000000	/* a program cannot be killed while it waits for the NPU, and polling keeps a processor busy: both have a limit */
#define MAX_POLL_US	10000
#define AXI_COHERENT	0x2b		/* AxPROT 2, AxCACHE b: cacheable, for the HPC ports */
#define AXI_PLAIN	0x23

struct npu_buffer { void *cpu; dma_addr_t dma; size_t bytes; };
struct npu {
	void __iomem *regs;
	struct device *dev;
	struct miscdevice misc;
	struct completion done;
	struct mutex lock;		/* one list at a time */
	atomic_t open;
	struct npu_buffer buffer[REGIONS];
	int buffers, irq;
	u32 clock_hz;
	bool coherent, dead;
	char name[8];
};

static irqreturn_t npu_irq(int irq, void *p)
{
	struct npu *n = p;
	u32 what = readl_relaxed(n->regs + IRQ_STATUS);

	if (!what)
		return IRQ_NONE;
	writel(what, n->regs + IRQ_STATUS);
	complete(&n->done);
	return IRQ_HANDLED;
}

static int npu_idle(struct npu *n, u32 us)
{
	u32 s;

	return readl_poll_timeout(n->regs + STATUS, s, !(s & BUSY), 1, us);
}

/* The NPU stops and all its transfers have ended, or it is broken. */
static int npu_abort(struct npu *n)
{
	writel(1, n->regs + STATUS);
	if (npu_idle(n, 100000)) {
		n->dead = true;
		dev_err(n->dev, "the NPU does not stop\n");
		return -EIO;
	}
	return 0;
}

static int npu_run(struct npu *n, struct npu_cop_run *r)
{
	const struct npu_buffer *b;
	unsigned long left = 1;
	dma_addr_t list;
	u32 status;

	if (r->region >= n->buffers || !r->words || r->words > SZ_1G / 8)
		return -EINVAL;
	b = &n->buffer[r->region];
	if (r->offset % 64 || r->offset > b->bytes || r->words * 8ull > b->bytes - r->offset)
		return -EINVAL;
	list = b->dma + r->offset;
	if (n->dead)
		return -EIO;
	reinit_completion(&n->done);
	writel_relaxed(lower_32_bits(list), n->regs + LIST_LO);
	writel_relaxed(upper_32_bits(list), n->regs + LIST_HI);
	writel(r->words, n->regs + DOORBELL);		/* writel: after everything the program has written to its buffers */
	if (r->poll_us) {
		const ktime_t end = ktime_add_us(ktime_get(), min(r->poll_us, MAX_POLL_US));

		while (!completion_done(&n->done) && ktime_before(ktime_get(), end))
			cpu_relax();
	}
	left = wait_for_completion_timeout(&n->done, usecs_to_jiffies(min(r->timeout_us, MAX_WAIT_US)) + 1);
	if (!left && npu_abort(n))
		return -EIO;
	status = readl(n->regs + STATUS);		/* readl: before the program reads the results */
	if (!left) {
		writel(IRQ_DONE | IRQ_ERROR, n->regs + IRQ_STATUS);
		synchronize_irq(n->irq);		/* a late interrupt must not end the next list */
	}
	r->error = left ? status >> 8 & 15 : 6;
	r->cycles = readl_relaxed(n->regs + CYCLES);
	r->count = readl_relaxed(n->regs + COUNT);
	return 0;
}

static int npu_alloc(struct npu *n, struct npu_cop_buffer *a)
{
	struct npu_buffer *b = &n->buffer[n->buffers];
	void __iomem *r = n->regs + REGION + 16 * n->buffers;

	if (n->buffers == REGIONS || !a->bytes || a->bytes > MAX_BUFFER)
		return -EINVAL;
	b->bytes = PAGE_ALIGN(a->bytes);
	b->cpu = dma_alloc_coherent(n->dev, b->bytes, &b->dma, GFP_KERNEL);	/* zeroed; cached if the device is coherent */
	if (!b->cpu)
		return -ENOMEM;
	writel(lower_32_bits(b->dma), r);
	writel(upper_32_bits(b->dma), r + 4);
	writel(lower_32_bits(b->bytes), r + 8);
	writel(upper_32_bits(b->bytes), r + 12);
	a->region = n->buffers;
	a->offset = (u64)n->buffers << 32;
	smp_store_release(&n->buffers, n->buffers + 1);			/* npu_mmap() does not take the lock */
	return 0;
}

static long npu_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct npu *n = container_of(f->private_data, struct npu, misc);
	void __user *p = (void __user *)arg;
	union { struct npu_cop_info info; struct npu_cop_buffer buffer; struct npu_cop_run run; struct npu_cop_reg reg; } u = {};
	const size_t size = _IOC_SIZE(cmd);
	int e = 0;

	if (_IOC_TYPE(cmd) != 'N' || size > sizeof(u))
		return -ENOTTY;
	if ((_IOC_DIR(cmd) & _IOC_WRITE) && copy_from_user(&u, p, size))
		return -EFAULT;
	if (mutex_lock_interruptible(&n->lock))
		return -ERESTARTSYS;
	switch (cmd) {
	case NPU_COP_INFO:
		u.info = (struct npu_cop_info){ readl(n->regs + ID), readl(n->regs + CONFIG), readl(n->regs + CONFIG2), readl(n->regs + VERSION),
						n->clock_hz, n->coherent };
		break;
	case NPU_COP_ALLOC:
		e = npu_alloc(n, &u.buffer);
		break;
	case NPU_COP_RUN:
		e = npu_run(n, &u.run);
		break;
	case NPU_COP_READ:
		if (u.reg.reg >= 0x40 || u.reg.reg % 4)
			e = -EINVAL;
		else
			u.reg.value = readl(n->regs + u.reg.reg);
		break;
	default:
		e = -ENOTTY;
	}
	mutex_unlock(&n->lock);
	if (!e && copy_to_user(p, &u, size))
		e = -EFAULT;
	return e;
}

static int npu_mmap(struct file *f, struct vm_area_struct *v)
{
	struct npu *n = container_of(f->private_data, struct npu, misc);
	const unsigned long i = v->vm_pgoff >> (32 - PAGE_SHIFT);
	const struct npu_buffer *b;

	if (i >= smp_load_acquire(&n->buffers) || (v->vm_pgoff & ((1ul << (32 - PAGE_SHIFT)) - 1)))
		return -EINVAL;
	b = &n->buffer[i];
	if (v->vm_end - v->vm_start > b->bytes)
		return -EINVAL;
	v->vm_pgoff = 0;
	return dma_mmap_coherent(n->dev, v, b->cpu, b->dma, b->bytes);
}

static int npu_open(struct inode *inode, struct file *f)
{
	struct npu *n = container_of(f->private_data, struct npu, misc);

	if (n->dead)
		return -EIO;
	return atomic_cmpxchg(&n->open, 0, 1) ? -EBUSY : 0;
}

/* The last mapping holds the file, so no program sees the buffers any more. */
static int npu_release(struct inode *inode, struct file *f)
{
	struct npu *n = container_of(f->private_data, struct npu, misc);

	if (!n->dead && (readl(n->regs + STATUS) & BUSY))
		npu_abort(n);
	while (n->buffers) {
		struct npu_buffer *b = &n->buffer[--n->buffers];

		writel(0, n->regs + REGION + 16 * n->buffers + 8);
		writel(0, n->regs + REGION + 16 * n->buffers + 12);
		if (!n->dead)				/* a broken NPU may still write */
			dma_free_coherent(n->dev, b->bytes, b->cpu, b->dma);
	}
	atomic_set(&n->open, 0);
	return 0;
}

static const struct file_operations npu_fops = {
	.owner = THIS_MODULE,
	.open = npu_open,
	.release = npu_release,
	.unlocked_ioctl = npu_ioctl,
	.compat_ioctl = compat_ptr_ioctl,
	.mmap = npu_mmap,
};

static int npu_probe(struct platform_device *pdev)
{
	static atomic_t count = ATOMIC_INIT(0);
	struct device *dev = &pdev->dev;
	struct npu *n;
	struct clk *clk;
	int irq, e, i;

	n = devm_kzalloc(dev, sizeof(*n), GFP_KERNEL);
	if (!n)
		return -ENOMEM;
	n->dev = dev;
	n->regs = devm_platform_ioremap_resource(pdev, 0);
	if (IS_ERR(n->regs))
		return PTR_ERR(n->regs);
	clk = devm_clk_get_optional_enabled(dev, NULL);
	if (IS_ERR(clk))
		return dev_err_probe(dev, PTR_ERR(clk), "clock\n");
	n->clock_hz = clk_get_rate(clk);
	irq = platform_get_irq(pdev, 0);
	if (irq < 0)
		return irq;
	if (readl(n->regs + ID) != MAGIC || readl(n->regs + VERSION) >> 16 != INTERFACE)
		return dev_err_probe(dev, -ENODEV, "not an NPU this driver knows: %08x %08x\n", readl(n->regs + ID), readl(n->regs + VERSION));
	e = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(40));
	if (e)
		return e;
	n->coherent = device_get_dma_attr(dev) == DEV_DMA_COHERENT;
	n->irq = irq;
	mutex_init(&n->lock);
	init_completion(&n->done);
	if (readl(n->regs + STATUS) & BUSY && npu_abort(n))
		return -EIO;
	for (i = 0; i < REGIONS; i++) {
		writel(0, n->regs + REGION + 16 * i + 8);
		writel(0, n->regs + REGION + 16 * i + 12);
	}
	writel(n->coherent ? AXI_COHERENT : AXI_PLAIN, n->regs + AXI);
	writel(~0, n->regs + IRQ_STATUS);
	/* The handler does two register accesses and a wake-up: also with PREEMPT_RT it needs no thread, which would be one more task switch. */
	e = devm_request_irq(dev, irq, npu_irq, IRQF_NO_THREAD, dev_name(dev), n);
	if (e)
		return e;
	writel(IRQ_DONE | IRQ_ERROR, n->regs + IRQ_ENABLE);
	snprintf(n->name, sizeof(n->name), "npu%d", atomic_inc_return(&count) - 1);
	n->misc = (struct miscdevice){ .minor = MISC_DYNAMIC_MINOR, .name = n->name, .fops = &npu_fops, .parent = dev, .mode = 0660 };
	e = misc_register(&n->misc);
	if (e)
		return e;
	platform_set_drvdata(pdev, n);
	dev_info(dev, "%s: %u x %u MACs, %u engines, %u KB each, %s\n", n->name, readl(n->regs + CONFIG) >> 24, readl(n->regs + CONFIG) >> 24,
		 readl(n->regs + CONFIG2) & 255, readl(n->regs + CONFIG) & 0xffff, n->coherent ? "coherent" : "not coherent");
	return 0;
}

static void npu_remove(struct platform_device *pdev)
{
	struct npu *n = platform_get_drvdata(pdev);

	misc_deregister(&n->misc);
	writel(0, n->regs + IRQ_ENABLE);
}

static const struct of_device_id npu_of_match[] = { { .compatible = "edge-npu,npu-cop" }, {} };
MODULE_DEVICE_TABLE(of, npu_of_match);

static struct platform_driver npu_driver = {
	.probe = npu_probe,
	.remove = npu_remove,
	.driver = { .name = "npu_cop", .of_match_table = npu_of_match, .suppress_bind_attrs = true },
};
module_platform_driver(npu_driver);
MODULE_DESCRIPTION("NPU coprocessor");
MODULE_LICENSE("GPL");

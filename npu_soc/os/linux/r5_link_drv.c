// SPDX-License-Identifier: GPL-2.0-only OR Apache-2.0
/*
 * Linux driver of the link to the firmware of a Cortex-R5F (npu_soc/os/link/link.h): /dev/r5link.
 *
 * The messages do not go through the kernel: the program maps the shared memory. The driver does what a program cannot do for itself:
 *   - it tells the firmware when the program ends, however it ends, even if children of it still have the file open;
 *   - it lets the program sleep until the firmware rings (an inter-processor interrupt). There is no way for Linux to interrupt the firmware;
 *   - it allows one program that writes and any number that only read, and nobody can write into the firmware's half.
 *
 * mmap() at 0: the firmware's half, read-only; at 512 KB: the program's half, only if the file was opened for writing. Neither is cached.
 * read(): 4 bytes, how often the firmware has rung; waits until this number is another one than at the last read(). poll() works too.
 */
#include <linux/fs.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/of_address.h>
#include <linux/platform_device.h>
#include <linux/poll.h>
#include <linux/sched.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/wait.h>

enum { IPI_ISR = 0x10, IPI_IER = 0x18, IPI_IDR = 0x1c };	/* one channel of the inter-processor interrupts, UG1087 */
#define FROM_R5		(BIT(8) | BIT(9))	/* RPU_0, RPU_1 */
#define HALF		SZ_512K			/* LINK_HALF in link.h; the program's half begins with its session number */

struct r5_link {
	void __iomem *ipi, *memory;
	struct resource where;
	struct miscdevice misc;
	wait_queue_head_t wait;
	atomic_t rung;
	struct mutex lock;		/* for the writer, `mapped` and `left` */
	struct r5_link_file *writer;
};
struct r5_link_file {
	struct r5_link *l;
	fl_owner_t owner;		/* the program that has opened it */
	u32 seen;			/* `rung` at the last read() */
	int mapped;			/* mappings through which it can write */
	bool left;
};

static irqreturn_t r5_link_irq(int irq, void *p)
{
	struct r5_link *l = p;
	u32 what = readl_relaxed(l->ipi + IPI_ISR);

	if (!what)
		return IRQ_NONE;
	writel_relaxed(what, l->ipi + IPI_ISR);
	readl(l->ipi + IPI_ISR);	/* it is cleared now: whatever the firmware writes after this point rings again */
	atomic_inc(&l->rung);
	wake_up_interruptible(&l->wait);
	return IRQ_HANDLED;
}

/* Nobody is there. After everything the program has written, and before what the next one writes. */
static void r5_link_nobody(struct r5_link *l)
{
	mb();
	writel_relaxed(0, l->memory + HALF);
	mb();
}

/* With the lock: the program has left, or one of its mappings has gone after that. Another one may come as soon as this one cannot write any more. */
static void r5_link_left(struct r5_link_file *o)
{
	if (o->l->writer != o || !o->left)
		return;
	r5_link_nobody(o->l);
	if (!o->mapped)
		o->l->writer = NULL;
}

static int r5_link_open(struct inode *inode, struct file *f)
{
	struct r5_link *l = container_of(f->private_data, struct r5_link, misc);
	struct r5_link_file *o = kzalloc(sizeof(*o), GFP_KERNEL);
	bool busy = false;

	if (!o)
		return -ENOMEM;
	o->l = l;
	o->owner = current->files;
	o->seen = atomic_read(&l->rung);
	if (f->f_mode & FMODE_WRITE) {
		scoped_guard(mutex, &l->lock) {
			busy = l->writer;
			if (!busy)
				l->writer = o;
		}
	}
	if (busy) {
		kfree(o);
		return -EBUSY;
	}
	f->private_data = o;
	return stream_open(inode, f);
}

/* The program has closed the file, or it has ended. As with POSIX locks, copies of the file descriptor in its children do not count. */
static int r5_link_flush(struct file *f, fl_owner_t id)
{
	struct r5_link_file *o = f->private_data;

	if (id == o->owner) {
		guard(mutex)(&o->l->lock);
		o->left = true;
		r5_link_left(o);
	}
	return 0;
}

static int r5_link_release(struct inode *inode, struct file *f)		/* the last file descriptor and the last mapping have gone */
{
	struct r5_link_file *o = f->private_data;

	scoped_guard(mutex, &o->l->lock) {
		o->left = true;
		r5_link_left(o);
	}
	kfree(o);
	return 0;
}

static ssize_t r5_link_read(struct file *f, char __user *to, size_t n, loff_t *at)
{
	struct r5_link_file *o = f->private_data;
	u32 rung;

	if (n < sizeof(rung))
		return -EINVAL;
	if ((f->f_flags & O_NONBLOCK) && atomic_read(&o->l->rung) == READ_ONCE(o->seen))
		return -EAGAIN;
	if (wait_event_interruptible(o->l->wait, atomic_read(&o->l->rung) != READ_ONCE(o->seen)))
		return -ERESTARTSYS;
	rung = atomic_read(&o->l->rung);
	WRITE_ONCE(o->seen, rung);
	return copy_to_user(to, &rung, sizeof(rung)) ? -EFAULT : sizeof(rung);
}

static __poll_t r5_link_poll(struct file *f, poll_table *t)
{
	struct r5_link_file *o = f->private_data;

	poll_wait(f, &o->l->wait, t);
	return atomic_read(&o->l->rung) != READ_ONCE(o->seen) ? EPOLLIN | EPOLLRDNORM : 0;
}

static void r5_link_vm_open(struct vm_area_struct *v)			/* a mapping has been split or moved */
{
	struct r5_link_file *o = v->vm_file->private_data;

	guard(mutex)(&o->l->lock);
	o->mapped++;
}

static void r5_link_vm_close(struct vm_area_struct *v)
{
	struct r5_link_file *o = v->vm_file->private_data;

	guard(mutex)(&o->l->lock);
	o->mapped--;
	r5_link_left(o);
}

static const struct vm_operations_struct r5_link_vm_ops = { .open = r5_link_vm_open, .close = r5_link_vm_close };

static int r5_link_mmap(struct file *f, struct vm_area_struct *v)
{
	struct r5_link_file *o = f->private_data;
	const unsigned long at = v->vm_pgoff << PAGE_SHIFT, bytes = v->vm_end - v->vm_start;
	int e;

	if ((at && at != HALF) || bytes > HALF || !(v->vm_flags & VM_MAYSHARE))	/* not VM_SHARED: a file that is open only for reading does not get it */
		return -EINVAL;
	if (at ? !(f->f_mode & FMODE_WRITE) : v->vm_flags & VM_WRITE)
		return -EACCES;
	if (!at)
		vm_flags_clear(v, VM_MAYWRITE);
	vm_flags_set(v, VM_DONTCOPY);					/* a child process is another program */
	v->vm_page_prot = pgprot_writecombine(v->vm_page_prot);
	guard(mutex)(&o->l->lock);
	if (at && o->left)
		return -EBADF;
	e = remap_pfn_range(v, v->vm_start, PHYS_PFN(o->l->where.start + at), bytes, v->vm_page_prot);
	if (!e && at) {
		v->vm_ops = &r5_link_vm_ops;
		o->mapped++;
	}
	return e;
}

static const struct file_operations r5_link_fops = {
	.owner = THIS_MODULE,
	.open = r5_link_open,
	.flush = r5_link_flush,
	.release = r5_link_release,
	.read = r5_link_read,
	.poll = r5_link_poll,
	.mmap = r5_link_mmap,
};

static int r5_link_probe(struct platform_device *pdev)
{
	struct device *dev = &pdev->dev;
	struct device_node *memory;
	struct r5_link *l;
	int irq, e = -ENODEV;

	l = devm_kzalloc(dev, sizeof(*l), GFP_KERNEL);
	if (!l)
		return -ENOMEM;
	l->ipi = devm_platform_ioremap_resource(pdev, 0);
	if (IS_ERR(l->ipi))
		return PTR_ERR(l->ipi);
	memory = of_parse_phandle(dev->of_node, "memory-region", 0);
	if (memory)
		e = of_address_to_resource(memory, 0, &l->where);
	of_node_put(memory);
	if (e || resource_size(&l->where) < 2 * HALF)
		return dev_err_probe(dev, e ? e : -EINVAL, "memory-region: 1 MB of reserved memory (no-map)\n");
	l->memory = devm_ioremap_wc(dev, l->where.start, 2 * HALF);
	if (!l->memory)
		return -ENOMEM;
	irq = platform_get_irq(pdev, 0);
	if (irq < 0)
		return irq;
	init_waitqueue_head(&l->wait);
	e = devm_mutex_init(dev, &l->lock);
	if (e)
		return e;
	r5_link_nobody(l);		/* the program that was attached before Linux started again */
	writel(~0, l->ipi + IPI_IDR);
	writel(~0, l->ipi + IPI_ISR);
	e = devm_request_irq(dev, irq, r5_link_irq, 0, dev_name(dev), l);
	if (e)
		return e;
	writel(FROM_R5, l->ipi + IPI_IER);
	l->misc = (struct miscdevice){ .minor = MISC_DYNAMIC_MINOR, .name = "r5link", .fops = &r5_link_fops, .parent = dev, .mode = 0660 };
	platform_set_drvdata(pdev, l);
	e = misc_register(&l->misc);
	if (e)
		writel(~0, l->ipi + IPI_IDR);
	return e;
}

static void r5_link_remove(struct platform_device *pdev)
{
	struct r5_link *l = platform_get_drvdata(pdev);

	misc_deregister(&l->misc);
	writel(~0, l->ipi + IPI_IDR);
}

static const struct of_device_id r5_link_of_match[] = { { .compatible = "edge-npu,r5-link" }, {} };
MODULE_DEVICE_TABLE(of, r5_link_of_match);

static struct platform_driver r5_link_driver = {
	.probe = r5_link_probe,
	.remove = r5_link_remove,
	.driver = { .name = "r5_link", .of_match_table = r5_link_of_match, .suppress_bind_attrs = true },
};
module_platform_driver(r5_link_driver);
MODULE_DESCRIPTION("Link to the firmware of a Cortex-R5F");
MODULE_LICENSE("GPL");

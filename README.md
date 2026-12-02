## ParDev - parallel device memory access.

The simple library that provides generic interface to device memory.
Name of this library is shortcut from 'parallel device' - parallel device memory.

The library provides interface for CPU device, OpenCL device and CUDA device.
The library provides reading and writing device memory, memory mapping and
memory creation. This library uses `opencl3` library to access OpenCL devices and `cudarc`
to access CUDA devices. This library uses `aligned-vec` library to operate on
aligned data.

The library provides few various object types:
* device object - object that represents device and allow to create data.
* data holder - base object that holds memory.
* data slices - this object comes from data holder.
* data reader, data writer - object returned after data mapping operation.

Any data holder and data slice has own range of elements that specifies range of elements
to operate. This range is not RECURSIVE and specifies range of elements for base data holder.
Range can be changed by RangedData interface if object supports it.
Data slices provides read/write operations but slice copy operations. Only data holder
can create data slice and same data holder provides data slice interfaces.

Standard scheme of usage is:
1. Create data by data creator and device object.
2. Do read/write operation by copy_from_slice or copy_to_slice or process or process_mut.
3. Pass data holder internals to device kernel (object that executes operations).
4. Get processed data by releasing data holder.

About concurrency in OpenCL and CUDA. By default device objects holds own command queue
or CUDA stream that is independent to each other. It is possible to specify own
an OpenCL command queue or a CUDA stream to device object.

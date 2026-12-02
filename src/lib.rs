//! The simple library that provides generic interface to device memory.
//! Name of this library is shortcut from 'parallel device' - parallel device memory.
//!
//! The library provides interface for CPU device, OpenCL device and CUDA device.
//! The library provides reading and writing device memory, memory mapping and
//! memory creation. This library uses `opencl3` library to access OpenCL devices and `cudarc`
//! to access CUDA devices. This library uses `aligned-vec` library to operate on
//! aligned data.
//!
//! The library provides few various object types:
//! * device object - object that represents device and allow to create data.
//! * data holder - base object that holds memory.
//! * data slices - this object comes from data holder.
//! * data reader, data writer - object returned after data mapping operation.
//!
//! Any data holder and data slice has own range of elements that specifies range of elements
//! to operate. This range is not RECURSIVE and specifies range of elements for base data holder.
//! Range can be changed by RangedData interface if object supports it.
//! Data slices provides read/write operations but slice copy operations. Only data holder
//! can create data slice and same data holder provides data slice interfaces.
//!
//! Standard scheme of usage is:
//! 1. Create data by data creator and device object.
//! 2. Do read/write operation by copy_from_slice or copy_to_slice or process or process_mut.
//! 3. Pass data holder internals to device kernel (object that executes operations).
//! 4. Get processed data by releasing data holder.
//!
//! About concurrency in OpenCL and CUDA. By default device objects holds own command queue
//! or CUDA stream that is independent to each other. It is possible to specify own
//! an OpenCL command queue or a CUDA stream to device object.

pub use aligned_vec;
use aligned_vec::{ConstAlign, avec};

use std::ops::{Range, RangeFrom};

pub use rayon;
pub mod cpu;
#[cfg(feature = "cuda")]
pub use cudarc;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "opencl")]
pub use opencl3;
#[cfg(feature = "opencl")]
pub mod opencl;

// IMPORTANT: Info about zero length slices and data holders.
// Zero length data holders are not allowed.
// Zero length data slices are allowed.
// Setting zero length ranges to data objects is allowed.
// Copying data objects to new data holders is not allowed.

// IMPORTANT: Setting range of data holders and data slices:
// Given range embraces whole original data holder range.
// If data holder is 100 element data. Data slice that set range 10..50 and new range
// is 10 to 49 elements of original data holder regardless previous range of data slice.

//
// Device interface
//

/// Constant that defines sage alignment in bytes.
pub const SAFE_ALIGN: usize = 256;

/// Aligned vector type.
pub type AVec<T> = aligned_vec::AVec<T, ConstAlign<SAFE_ALIGN>>;

/// Device object trait
pub trait DeviceObject {}

/// Creator of device object.
pub trait NewFromDeviceObject<D: DeviceObject> {
    type Error;
    fn new_from_devobject(devobj: &D) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Creator of device object with 1 parameter.
pub trait NewFromDeviceObjectWithParam<D: DeviceObject, T> {
    type Error;
    fn new_from_devobject(devobj: &D, param0: T) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Creator of device object with 2 parameters.
pub trait NewFromDeviceObjectWith2Params<D: DeviceObject, T, T2> {
    type Error;
    fn new_from_devobject(devobj: &D, param0: T, param1: T2) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Creator of device object with 3 parameters.
pub trait NewFromDeviceObjectWith3Params<D: DeviceObject, T, T2, T3> {
    type Error;
    fn new_from_devobject(
        devobj: &D,
        param0: T,
        param1: T2,
        param2: T3,
    ) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Creator of device object with 4 parameters.
pub trait NewFromDeviceObjectWith4Params<D: DeviceObject, T, T2, T3, T4> {
    type Error;
    fn new_from_devobject(
        devobj: &D,
        param0: T,
        param1: T2,
        param2: T3,
        param3: T4,
    ) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Unsafe creator of device object.
pub unsafe trait UnsafeNewFromDeviceObject<D: DeviceObject> {
    type Error;
    unsafe fn new_from_devobject(devobj: &D) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Unsafe creator of device object with 1 parameter.
pub unsafe trait UnsafeNewFromDeviceObjectWithParam<D: DeviceObject, T> {
    type Error;
    unsafe fn new_from_devobject(devobj: &D, param0: T) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Unsafe creator of device object with 2 parameters.
pub unsafe trait UnsafeNewFromDeviceObjectWith2Params<D: DeviceObject, T, T2> {
    type Error;
    unsafe fn new_from_devobject(devobj: &D, param0: T, param1: T2) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Unsafe creator of device object with 3 parameters.
pub unsafe trait UnsafeNewFromDeviceObjectWith3Params<D: DeviceObject, T, T2, T3> {
    type Error;
    unsafe fn new_from_devobject(
        devobj: &D,
        param0: T,
        param1: T2,
        param2: T3,
    ) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Unsafe creator of device object with 4 parameters.
pub unsafe trait UnsafeNewFromDeviceObjectWith4Params<D: DeviceObject, T, T2, T3, T4> {
    type Error;
    unsafe fn new_from_devobject(
        devobj: &D,
        param0: T,
        param1: T2,
        param2: T3,
        param3: T4,
    ) -> Result<Self, Self::Error>
    where
        Self: Sized;
}

/// Data reader.
pub trait DataReader<T> {
    /// Reads data and returns slice to data.
    fn get(&self) -> &[T];
}

/// Data writer.
pub trait DataWriter<T> {
    /// Reads data and returns mutable slice to data.
    fn get_mut(&mut self) -> &mut [T];
}

/// Data host reader - interface for host data - used by CPU objects.
pub trait DataHostReader<T> {
    /// Reads data and returns slice to data.
    fn host_get(&self) -> &[T];
}

/// Data host writer - interface for host data - used by CPU objects.
pub trait DataHostWriter<T> {
    /// Reads data and returns mutable slice to data.
    fn host_get_mut(&mut self) -> &mut [T];
}

/// Data map interface.
pub trait DataMap<'a, T, DR: DataReader<T>>: Sized {
    type ErrorType;
    /// Get reader.
    fn get(&'a self) -> Result<DR, Self::ErrorType>;
}

/// Data slice interface.
pub trait DataSlice<T> {
    type ErrorType;
    /// Returns length.
    fn len(&self) -> usize;
    /// Process data in data holder.
    fn process<F, Out>(&self, f: F) -> Result<Out, Self::ErrorType>
    where
        F: FnMut(&[T]) -> Out;
    /// Copy to slice. Slice must have same length as data holder.
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), Self::ErrorType>;
    /// Index - get value from position
    fn index(&self, pos: usize) -> Result<T, Self::ErrorType>;
    // if empty
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Mutable data map interface.
pub trait DataMapMut<'a, T, DW: DataWriter<T>>: Sized {
    type ErrorType;
    /// Get writer.
    fn get_mut(&'a mut self) -> Result<DW, Self::ErrorType>;
}

/// Mutable data slice interface.
pub trait DataSliceMut<T> {
    type ErrorType;
    /// Process mutually data in data holder.
    fn process_mut<F, Out>(&mut self, f: F) -> Result<Out, Self::ErrorType>
    where
        F: FnMut(&mut [T]) -> Out;
    /// Copy from slice. Slice must have same length as data holder.
    fn copy_from_slice(&mut self, data: &[T]) -> Result<(), Self::ErrorType>;
    /// Fill data.
    fn fill(&mut self, value: T) -> Result<(), Self::ErrorType>;
}

/// Data holder interface.
pub trait DataHolder<T> {
    type ErrorType;
    /// Copy to new data holder.
    fn copy(&self) -> Result<Self, Self::ErrorType>
    where
        Self: Sized;
    /// Release.
    fn release(self) -> Result<AVec<T>, Self::ErrorType>;
    /// Free.
    fn free(self);
}

/// Data slice creator.
pub trait DataSliceCreator<'a, T, DS, DSM>
where
    DS: DataSlice<T>,
    DSM: DataSliceMut<T>,
{
    /// Get data slice.
    fn data_slice(&'a self, range: Range<usize>) -> DS;
    /// Get data slice mut.
    fn data_slice_mut(&'a mut self, range: Range<usize>) -> DSM;
}

/// Ranged data.
pub trait RangedData {
    /// Set range of data in data holder. After setup data holder has length of range.
    fn set_range(&mut self, range: Range<usize>);
    #[inline]
    fn set_range_from(&mut self, range: RangeFrom<usize>) {
        self.set_range(range.start..usize::MAX);
    }
    /// Get data holder range.
    fn range(&self) -> Range<usize>;
}

/// Data creator.
pub trait DataCreator<T, D: DataHolder<T>> {
    type ErrorType;
    /// Creates new data with given length in elements.
    fn new_data(&self, len: usize) -> Result<D, Self::ErrorType>;
    /// Creates uninitialized new data with given length in elements.
    unsafe fn new_data_uninit(&self, len: usize) -> Result<D, Self::ErrorType>;
    /// Creates data from aligned vector.
    fn data_from_avec(&self, d: AVec<T>) -> Result<D, Self::ErrorType>;
    /// Creates data from slice.
    fn data_from_slice(&self, d: &[T]) -> Result<D, Self::ErrorType>;
}

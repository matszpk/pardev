//! This module provides data interface for OpenCL devices.

use super::*;

use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::Device;
use opencl3::error_codes::ClError;
use opencl3::memory::{Buffer, CL_MAP_READ, CL_MAP_WRITE, CL_MEM_READ_WRITE, ClMem};
use opencl3::types::{CL_BLOCKING, cl_mem, cl_mem_flags};

use std::mem::size_of;
use std::ops::Deref;
use std::sync::Arc;

/// OpenCL Data reader.
///
/// See more in [DataReader].
pub struct OpenCLDataReader<'a, T> {
    holder: &'a OpenCLDataHolder<T>,
    mem: &'a [T],
}

impl<'a, T> OpenCLDataReader<'a, T> {
    fn new(holder: &'a OpenCLDataHolder<T>, range: &Range<usize>) -> Result<Self, ClError> {
        let xrange = if !range.is_empty() {
            range.start..range.end
        } else {
            0..1
        };
        let mem = unsafe {
            let mut ptr: cl_mem = std::ptr::null_mut();
            holder.cmd_queue.enqueue_map_buffer(
                &holder.buffer,
                CL_BLOCKING,
                CL_MAP_READ,
                size_of::<T>() * xrange.start,
                size_of::<T>() * (xrange.end - xrange.start),
                &mut ptr,
                &[],
            )?;
            ptr
        };
        Ok(Self {
            holder,
            mem: unsafe { std::slice::from_raw_parts(mem.cast::<T>(), range.end - range.start) },
        })
    }
}

impl<'a, T> DataReader<T> for OpenCLDataReader<'a, T> {
    #[inline]
    fn get(&self) -> &[T] {
        self.mem
    }
}

impl<'a, T> Drop for OpenCLDataReader<'a, T> {
    fn drop(&mut self) {
        unsafe {
            let mem: cl_mem = self.mem.as_ptr().cast_mut().cast();
            self.holder
                .cmd_queue
                .enqueue_unmap_mem_object(self.holder.buffer.get(), mem, &[])
                .unwrap();
            self.holder.cmd_queue.finish().unwrap();
        }
    }
}

/// OpenCL Data writer.
///
/// See more in [DataWriter].
pub struct OpenCLDataWriter<'a, T> {
    holder: &'a OpenCLDataHolder<T>,
    mem: &'a mut [T],
}

impl<'a, T> OpenCLDataWriter<'a, T> {
    fn new(holder: &'a OpenCLDataHolder<T>, range: &Range<usize>) -> Result<Self, ClError> {
        let xrange = if !range.is_empty() {
            range.start..range.end
        } else {
            0..1
        };
        let mem = unsafe {
            let mut ptr: cl_mem = std::ptr::null_mut();
            holder.cmd_queue.enqueue_map_buffer(
                &holder.buffer,
                CL_BLOCKING,
                CL_MAP_WRITE,
                size_of::<T>() * xrange.start,
                size_of::<T>() * (xrange.end - xrange.start),
                &mut ptr,
                &[],
            )?;
            ptr
        };
        Ok(Self {
            holder,
            mem: unsafe {
                std::slice::from_raw_parts_mut(mem.cast::<T>(), range.end - range.start)
            },
        })
    }
}

impl<'a, T> DataWriter<T> for OpenCLDataWriter<'a, T> {
    #[inline]
    fn get_mut(&mut self) -> &mut [T] {
        self.mem
    }
}

impl<'a, T> Drop for OpenCLDataWriter<'a, T> {
    fn drop(&mut self) {
        unsafe {
            let mem: cl_mem = self.mem.as_mut_ptr().cast();
            self.holder
                .cmd_queue
                .enqueue_unmap_mem_object(self.holder.buffer.get(), mem, &[])
                .unwrap();
            self.holder.cmd_queue.finish().unwrap();
        }
    }
}

//

trait OpenCLDHHandler<T> {
    fn dh_handle(&self) -> &OpenCLDataHolder<T>;
}

trait OpenCLDHHandlerMut<T> {
    fn dh_handle_mut(&mut self) -> &mut OpenCLDataHolder<T>;
}

/// OpenCL Data holder.
///
/// See more in [DataHolder].
pub struct OpenCLDataHolder<T> {
    len: usize,
    context: Arc<Context>,
    cmd_queue: Arc<CommandQueue>,
    cl12: bool,
    pub(crate) buffer: Buffer<T>,
    pub(crate) range: Range<usize>,
}

impl<T> OpenCLDataHolder<T> {
    pub fn context(&self) -> Arc<Context> {
        self.context.clone()
    }
    pub fn cmd_queue(&self) -> Arc<CommandQueue> {
        self.cmd_queue.clone()
    }
    pub fn set_cmd_queue(&mut self, new_cmd_queue: Arc<CommandQueue>) {
        assert!(new_cmd_queue.context().unwrap() == self.context.get());
        self.cmd_queue = new_cmd_queue;
    }
}

/// OpenCL Data slice.
pub struct OpenCLDataSlice<'a, T> {
    dh: &'a OpenCLDataHolder<T>,
    range: Range<usize>,
}

/// Mutable OpenCL Data slice.
pub struct OpenCLDataSliceMut<'a, T> {
    dh: &'a mut OpenCLDataHolder<T>,
    range: Range<usize>,
}

impl<T> OpenCLDHHandler<T> for OpenCLDataHolder<T> {
    #[inline]
    fn dh_handle(&self) -> &OpenCLDataHolder<T> {
        self
    }
}

impl<T> OpenCLDHHandlerMut<T> for OpenCLDataHolder<T> {
    #[inline]
    fn dh_handle_mut(&mut self) -> &mut OpenCLDataHolder<T> {
        self
    }
}

impl<'a, T> OpenCLDHHandler<T> for OpenCLDataSlice<'a, T> {
    #[inline]
    fn dh_handle(&self) -> &OpenCLDataHolder<T> {
        &self.dh
    }
}

impl<'a, T> OpenCLDHHandler<T> for OpenCLDataSliceMut<'a, T> {
    #[inline]
    fn dh_handle(&self) -> &OpenCLDataHolder<T> {
        &self.dh
    }
}

impl<'a, T> OpenCLDHHandlerMut<T> for OpenCLDataSliceMut<'a, T> {
    #[inline]
    fn dh_handle_mut(&mut self) -> &mut OpenCLDataHolder<T> {
        &mut self.dh
    }
}

/// Interface to get OpenCL buffer.
pub trait OpenCLDataBufferHandler<T> {
    /// Returns OpenCL buffer.
    unsafe fn buffer(&self) -> &Buffer<T>;
}
/// Interface to get mutable OpenCL buffer.
pub trait OpenCLDataBufferHandlerMut<T> {
    /// Returns mutable OpenCL buffer.
    unsafe fn buffer_mut(&mut self) -> &mut Buffer<T>;
}

const FILL_BUFFER_LEN: usize = 1024;

fn check_opencl_device_version(cmd_queue: &CommandQueue) -> Result<bool, ClError> {
    let device = Device::new(cmd_queue.device()?);
    let clversion = device.version()?;
    let cl12 = !clversion.starts_with("OpenCL 1.0")
        && clversion != "OpenCL 1.1"
        && !clversion.starts_with("OpenCL 1.1 ");
    Ok(cl12)
}

impl<T: Copy + Default> OpenCLDataHolder<T> {
    /// Creates new OpenCL data holder with `len` length. `context` is OpenCL context,
    /// `cmd_queue` is OpenCL command queue tied with context.
    /// `flags` are OpenCL memory flags.
    pub fn new(
        len: usize,
        context: Arc<Context>,
        cmd_queue: Arc<CommandQueue>,
        flags: cl_mem_flags,
    ) -> Result<OpenCLDataHolder<T>, ClError> {
        assert_ne!(len, 0);
        let buffer = unsafe { Buffer::create(context.deref(), flags, len, std::ptr::null_mut())? };
        let cl12 = check_opencl_device_version(&cmd_queue)?;
        let mut newdh = Self {
            len,
            context,
            cmd_queue,
            cl12,
            buffer,
            range: 0..len,
        };
        newdh.fill(T::default())?;
        Ok(newdh)
    }

    pub unsafe fn new_uninit(
        len: usize,
        context: Arc<Context>,
        cmd_queue: Arc<CommandQueue>,
        flags: cl_mem_flags,
    ) -> Result<OpenCLDataHolder<T>, ClError> {
        assert_ne!(len, 0);
        let buffer = unsafe { Buffer::create(context.deref(), flags, len, std::ptr::null_mut())? };
        let cl12 = check_opencl_device_version(&cmd_queue)?;
        Ok(Self {
            len,
            context,
            cmd_queue,
            cl12,
            buffer,
            range: 0..len,
        })
    }

    pub fn new_from_slice(
        data: &[T],
        context: Arc<Context>,
        cmd_queue: Arc<CommandQueue>,
        flags: cl_mem_flags,
    ) -> Result<OpenCLDataHolder<T>, ClError> {
        let len = data.len();
        assert_ne!(len, 0);
        let mut buffer =
            unsafe { Buffer::create(context.deref(), flags, len, std::ptr::null_mut())? };
        unsafe {
            cmd_queue.enqueue_write_buffer(&mut buffer, CL_BLOCKING, 0, &data, &[])?;
        }
        let cl12 = check_opencl_device_version(&cmd_queue)?;
        Ok(Self {
            len,
            context,
            cmd_queue,
            cl12,
            buffer,
            range: 0..len,
        })
    }
}

impl<T> OpenCLDataBufferHandler<T> for OpenCLDataHolder<T> {
    /// Returns reference to buffer that holds data.
    unsafe fn buffer(&self) -> &Buffer<T> {
        &self.buffer
    }
}

impl<T> OpenCLDataBufferHandlerMut<T> for OpenCLDataHolder<T> {
    /// Returns mutable reference to buffer that holds data.
    unsafe fn buffer_mut(&mut self) -> &mut Buffer<T> {
        &mut self.buffer
    }
}

impl<'a, T> OpenCLDataBufferHandler<T> for OpenCLDataSlice<'a, T> {
    /// Returns reference to buffer that holds data.
    unsafe fn buffer(&self) -> &Buffer<T> {
        &self.dh.buffer
    }
}

impl<'a, T> OpenCLDataBufferHandler<T> for OpenCLDataSliceMut<'a, T> {
    /// Returns reference to buffer that holds data.
    unsafe fn buffer(&self) -> &Buffer<T> {
        &self.dh.buffer
    }
}

impl<'a, T> OpenCLDataBufferHandlerMut<T> for OpenCLDataSliceMut<'a, T> {
    /// Returns mutable reference to buffer that holds data.
    unsafe fn buffer_mut(&mut self) -> &mut Buffer<T> {
        &mut self.dh.buffer
    }
}

impl<'a, T: Copy + Default> DataMap<'a, T, OpenCLDataReader<'a, T>> for OpenCLDataSlice<'a, T> {
    type ErrorType = ClError;
    fn get(&'a self) -> Result<OpenCLDataReader<'a, T>, ClError> {
        let range = self.range();
        OpenCLDataReader::new(self.dh_handle(), &range)
    }
}

impl<'a, T: Copy + Default> DataMap<'a, T, OpenCLDataReader<'a, T>> for OpenCLDataSliceMut<'a, T> {
    type ErrorType = ClError;
    fn get(&'a self) -> Result<OpenCLDataReader<'a, T>, ClError> {
        let range = self.range();
        OpenCLDataReader::new(self.dh_handle(), &range)
    }
}

impl<'a, T: Copy + Default> DataMap<'a, T, OpenCLDataReader<'a, T>> for OpenCLDataHolder<T> {
    type ErrorType = ClError;
    fn get(&'a self) -> Result<OpenCLDataReader<'a, T>, ClError> {
        let range = self.range();
        OpenCLDataReader::new(self.dh_handle(), &range)
    }
}

impl<'a, T: Copy + Default> DataSlice<T> for OpenCLDataSlice<'a, T> {
    type ErrorType = ClError;
    #[inline]
    fn len(&self) -> usize {
        let range = self.range();
        range.end - range.start
    }
    fn process<F, Out>(&self, mut f: F) -> Result<Out, ClError>
    where
        F: FnMut(&[T]) -> Out,
    {
        let range = self.range();
        let r = OpenCLDataReader::new(self.dh_handle(), &range)?;
        Ok(f(r.get()))
    }
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), ClError> {
        let range = self.range();
        if range.is_empty() {
            return Ok(());
        }
        let dh = self.dh_handle();
        assert_eq!(data.len(), range.end - range.start);
        unsafe {
            dh.cmd_queue.enqueue_read_buffer(
                &dh.buffer,
                CL_BLOCKING,
                size_of::<T>() * range.start,
                data,
                &[],
            )?;
        }
        Ok(())
    }
    fn index(&self, pos: usize) -> Result<T, ClError> {
        let range = self.range();
        let dh = self.dh_handle();
        assert!(pos < self.len());
        let mut out = [T::default()];
        unsafe {
            dh.cmd_queue.enqueue_read_buffer(
                &dh.buffer,
                CL_BLOCKING,
                size_of::<T>() * (range.start + pos),
                &mut out,
                &[],
            )?;
        }
        Ok(out[0])
    }
}

impl<'a, T: Copy + Default> DataSlice<T> for OpenCLDataSliceMut<'a, T> {
    type ErrorType = ClError;
    #[inline]
    fn len(&self) -> usize {
        let range = self.range();
        range.end - range.start
    }
    fn process<F, Out>(&self, mut f: F) -> Result<Out, ClError>
    where
        F: FnMut(&[T]) -> Out,
    {
        let range = self.range();
        let r = OpenCLDataReader::new(self.dh_handle(), &range)?;
        Ok(f(r.get()))
    }
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), ClError> {
        let range = self.range();
        if range.is_empty() {
            return Ok(());
        }
        let dh = self.dh_handle();
        assert_eq!(data.len(), range.end - range.start);
        unsafe {
            dh.cmd_queue.enqueue_read_buffer(
                &dh.buffer,
                CL_BLOCKING,
                size_of::<T>() * range.start,
                data,
                &[],
            )?;
        }
        Ok(())
    }
    fn index(&self, pos: usize) -> Result<T, ClError> {
        let range = self.range();
        let dh = self.dh_handle();
        assert!(pos < self.len());
        let mut out = [T::default()];
        unsafe {
            dh.cmd_queue.enqueue_read_buffer(
                &dh.buffer,
                CL_BLOCKING,
                size_of::<T>() * (range.start + pos),
                &mut out,
                &[],
            )?;
        }
        Ok(out[0])
    }
}

impl<T: Copy + Default> DataSlice<T> for OpenCLDataHolder<T> {
    type ErrorType = ClError;
    #[inline]
    fn len(&self) -> usize {
        let range = self.range();
        range.end - range.start
    }
    fn process<F, Out>(&self, mut f: F) -> Result<Out, ClError>
    where
        F: FnMut(&[T]) -> Out,
    {
        let range = self.range();
        let r = OpenCLDataReader::new(self.dh_handle(), &range)?;
        Ok(f(r.get()))
    }
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), ClError> {
        let range = self.range();
        if range.is_empty() {
            return Ok(());
        }
        let dh = self.dh_handle();
        assert_eq!(data.len(), range.end - range.start);
        unsafe {
            dh.cmd_queue.enqueue_read_buffer(
                &dh.buffer,
                CL_BLOCKING,
                size_of::<T>() * range.start,
                data,
                &[],
            )?;
        }
        Ok(())
    }
    fn index(&self, pos: usize) -> Result<T, ClError> {
        let range = self.range();
        let dh = self.dh_handle();
        assert!(pos < self.len());
        let mut out = [T::default()];
        unsafe {
            dh.cmd_queue.enqueue_read_buffer(
                &dh.buffer,
                CL_BLOCKING,
                size_of::<T>() * (range.start + pos),
                &mut out,
                &[],
            )?;
        }
        Ok(out[0])
    }
}

impl<'a, T: Copy> DataMapMut<'a, T, OpenCLDataWriter<'a, T>> for OpenCLDataSliceMut<'a, T> {
    type ErrorType = ClError;
    fn get_mut(&'a mut self) -> Result<OpenCLDataWriter<'a, T>, ClError> {
        let range = self.range();
        OpenCLDataWriter::new(self.dh_handle_mut(), &range)
    }
}

impl<'a, T: Copy> DataMapMut<'a, T, OpenCLDataWriter<'a, T>> for OpenCLDataHolder<T> {
    type ErrorType = ClError;
    fn get_mut(&'a mut self) -> Result<OpenCLDataWriter<'a, T>, ClError> {
        let range = self.range();
        OpenCLDataWriter::new(self.dh_handle_mut(), &range)
    }
}

impl<'a, T: Copy> DataSliceMut<T> for OpenCLDataSliceMut<'a, T> {
    type ErrorType = ClError;
    fn process_mut<F, Out>(&mut self, mut f: F) -> Result<Out, ClError>
    where
        F: FnMut(&mut [T]) -> Out,
    {
        let range = self.range();
        let mut w = OpenCLDataWriter::new(self.dh_handle_mut(), &range)?;
        Ok(f(w.get_mut()))
    }
    fn copy_from_slice(&mut self, data: &[T]) -> Result<(), ClError> {
        let range = self.range();
        if range.is_empty() {
            return Ok(());
        }
        let dh = self.dh_handle_mut();
        assert_eq!(data.len(), range.end - range.start);
        unsafe {
            dh.cmd_queue.enqueue_write_buffer(
                &mut dh.buffer,
                CL_BLOCKING,
                size_of::<T>() * range.start,
                data,
                &[],
            )?;
        }
        Ok(())
    }
    fn fill(&mut self, value: T) -> Result<(), ClError> {
        let range = self.range();
        if range.is_empty() {
            return Ok(());
        }
        let dh = self.dh_handle_mut();
        let tsize = size_of::<T>();
        if dh.cl12
            && [1, 2, 4, 8, 16, 32, 64, 128]
                .into_iter()
                .any(|x| x == tsize)
        {
            unsafe {
                dh.cmd_queue.enqueue_fill_buffer(
                    &mut dh.buffer,
                    &[value],
                    range.start * size_of::<T>(),
                    (range.end - range.start) * size_of::<T>(),
                    &[],
                )?;
            }
        } else {
            let end = range.end;
            let filled = vec![value; std::cmp::min(FILL_BUFFER_LEN, range.end - range.start)];
            for start in range.step_by(FILL_BUFFER_LEN) {
                let end = std::cmp::min(start + FILL_BUFFER_LEN, end);
                unsafe {
                    dh.cmd_queue.enqueue_write_buffer(
                        &mut dh.buffer,
                        CL_BLOCKING,
                        tsize * start,
                        &filled[0..end - start],
                        &[],
                    )?;
                }
            }
        }
        dh.cmd_queue.finish()?;
        Ok(())
    }
}

impl<T: Copy> DataSliceMut<T> for OpenCLDataHolder<T> {
    type ErrorType = ClError;
    fn process_mut<F, Out>(&mut self, mut f: F) -> Result<Out, ClError>
    where
        F: FnMut(&mut [T]) -> Out,
    {
        let range = self.range();
        let mut w = OpenCLDataWriter::new(self.dh_handle_mut(), &range)?;
        Ok(f(w.get_mut()))
    }
    fn copy_from_slice(&mut self, data: &[T]) -> Result<(), ClError> {
        let range = self.range();
        if range.is_empty() {
            return Ok(());
        }
        let dh = self.dh_handle_mut();
        assert_eq!(data.len(), range.end - range.start);
        unsafe {
            dh.cmd_queue.enqueue_write_buffer(
                &mut dh.buffer,
                CL_BLOCKING,
                size_of::<T>() * range.start,
                data,
                &[],
            )?;
        }
        Ok(())
    }
    fn fill(&mut self, value: T) -> Result<(), ClError> {
        let range = self.range();
        if range.is_empty() {
            return Ok(());
        }
        let dh = self.dh_handle_mut();
        let tsize = size_of::<T>();
        if dh.cl12
            && [1, 2, 4, 8, 16, 32, 64, 128]
                .into_iter()
                .any(|x| x == tsize)
        {
            unsafe {
                dh.cmd_queue.enqueue_fill_buffer(
                    &mut dh.buffer,
                    &[value],
                    range.start * size_of::<T>(),
                    (range.end - range.start) * size_of::<T>(),
                    &[],
                )?;
            }
        } else {
            let end = range.end;
            let filled = vec![value; std::cmp::min(FILL_BUFFER_LEN, range.end - range.start)];
            for start in range.step_by(FILL_BUFFER_LEN) {
                let end = std::cmp::min(start + FILL_BUFFER_LEN, end);
                unsafe {
                    dh.cmd_queue.enqueue_write_buffer(
                        &mut dh.buffer,
                        CL_BLOCKING,
                        tsize * start,
                        &filled[0..end - start],
                        &[],
                    )?;
                }
            }
        }
        dh.cmd_queue.finish()?;
        Ok(())
    }
}

impl<T: Copy + Default> DataHolder<T> for OpenCLDataHolder<T> {
    type ErrorType = ClError;
    fn copy(&self) -> Result<Self, ClError> {
        let len = self.len();
        assert_ne!(len, 0);
        let mut new = Self::new(
            len,
            self.context.clone(),
            self.cmd_queue.clone(),
            CL_MEM_READ_WRITE,
        )?;
        unsafe {
            self.cmd_queue.enqueue_copy_buffer(
                &self.buffer,
                &mut new.buffer,
                self.range.start * size_of::<T>(),
                0,
                len * size_of::<T>(),
                &[],
            )?;
        }
        self.cmd_queue.finish()?;
        Ok(new)
    }
    fn release(self) -> Result<AVec<T>, ClError> {
        let mut out = avec![[SAFE_ALIGN]| T::default(); self.len()];
        if !out.is_empty() {
            unsafe {
                self.cmd_queue.enqueue_read_buffer(
                    &self.buffer,
                    CL_BLOCKING,
                    size_of::<T>() * self.range.start,
                    &mut out[..],
                    &[],
                )?;
            }
        }
        Ok(out)
    }
    fn free(self) {}
}

impl<'a, T: Copy + Default>
    DataSliceCreator<'a, T, OpenCLDataSlice<'a, T>, OpenCLDataSliceMut<'a, T>>
    for OpenCLDataHolder<T>
{
    /// Get data slice.
    fn data_slice(&'a self, range: Range<usize>) -> OpenCLDataSlice<'a, T> {
        let range = std::cmp::min(self.len, range.start)..std::cmp::min(self.len, range.end);
        OpenCLDataSlice { dh: self, range }
    }
    /// Get data slice mut.
    fn data_slice_mut(&'a mut self, range: Range<usize>) -> OpenCLDataSliceMut<'a, T> {
        let range = std::cmp::min(self.len, range.start)..std::cmp::min(self.len, range.end);
        OpenCLDataSliceMut { dh: self, range }
    }
}

impl<T> RangedData for OpenCLDataHolder<T> {
    fn set_range(&mut self, range: Range<usize>) {
        self.range = std::cmp::min(self.len, range.start)..std::cmp::min(self.len, range.end);
        if self.range.start >= self.range.end {
            self.range = 0..0;
        }
    }
    fn range(&self) -> Range<usize> {
        self.range.clone()
    }
}

impl<'a, T> RangedData for OpenCLDataSlice<'a, T> {
    fn set_range(&mut self, range: Range<usize>) {
        self.range = std::cmp::min(self.dh.len, range.start)..std::cmp::min(self.dh.len, range.end);
        if self.range.start >= self.range.end {
            self.range = 0..0;
        }
    }
    fn range(&self) -> Range<usize> {
        self.range.clone()
    }
}

impl<'a, T> RangedData for OpenCLDataSliceMut<'a, T> {
    fn set_range(&mut self, range: Range<usize>) {
        self.range = std::cmp::min(self.dh.len, range.start)..std::cmp::min(self.dh.len, range.end);
        if self.range.start >= self.range.end {
            self.range = 0..0;
        }
    }
    fn range(&self) -> Range<usize> {
        self.range.clone()
    }
}

/// OpenCL Data reader for u32 elements.
pub type OpenCLDataReader32<'a> = OpenCLDataReader<'a, u32>;
/// OpenCL Data writer for u32 elements.
pub type OpenCLDataWriter32<'a> = OpenCLDataWriter<'a, u32>;
/// OpenCL Data holder for u32 elements.
pub type OpenCLDataHolder32 = OpenCLDataHolder<u32>;
/// OpenCL Data slice for u32 elements.
pub type OpenCLDataSlice32<'a> = OpenCLDataSlice<'a, u32>;
/// Mutable OpenCL Data slice for u32 elements.
pub type OpenCLDataSliceMut32<'a> = OpenCLDataSliceMut<'a, u32>;

/// OpenCL Data reader for u64 elements.
pub type OpenCLDataReader64<'a> = OpenCLDataReader<'a, u64>;
/// OpenCL Data writer for u64 elements.
pub type OpenCLDataWriter64<'a> = OpenCLDataWriter<'a, u64>;
/// OpenCL Data holder for u64 elements.
pub type OpenCLDataHolder64 = OpenCLDataHolder<u64>;
/// OpenCL Data slice for u64 elements.
pub type OpenCLDataSlice64<'a> = OpenCLDataSlice<'a, u64>;
/// Mutable OpenCL Data slice for u64 elements.
pub type OpenCLDataSliceMut64<'a> = OpenCLDataSliceMut<'a, u64>;

// Device object

/// OpenCL device object.
#[derive(Clone)]
pub struct OpenCLDeviceObject {
    context: Arc<Context>,
    cmd_queue: Arc<CommandQueue>,
}

impl OpenCLDeviceObject {
    /// Creates new device object from OpenCL device.
    pub fn new(device: &Device) -> Result<Self, ClError> {
        let context = Arc::new(Context::from_device(device)?);
        Self::new_from_context(context)
    }
    /// Creates new device object from OpenCL context.
    pub fn new_from_context(context: Arc<Context>) -> Result<Self, ClError> {
        let cmd_queue =
            Arc::new(unsafe { CommandQueue::create(&context, context.default_device(), 0)? });
        Ok(Self { context, cmd_queue })
    }
    /// Creates new device object from OpenCL context and OpenCL command queue.
    pub fn new_from_context_and_cmd_queue(
        context: Arc<Context>,
        cmd_queue: Arc<CommandQueue>,
    ) -> Result<Self, ClError> {
        assert!(cmd_queue.context()? == context.get());
        Ok(Self { context, cmd_queue })
    }

    /// Returns OpenCL context for this device object.
    pub fn context(&self) -> Arc<Context> {
        self.context.clone()
    }
    /// Returns OpenCL command queue for this device object.
    pub fn cmd_queue(&self) -> Arc<CommandQueue> {
        self.cmd_queue.clone()
    }
}

impl DeviceObject for OpenCLDeviceObject {}

impl<T: Copy + Default> DataCreator<T, OpenCLDataHolder<T>> for OpenCLDeviceObject {
    type ErrorType = ClError;
    fn new_data(&self, len: usize) -> Result<OpenCLDataHolder<T>, Self::ErrorType> {
        Ok(OpenCLDataHolder::new(
            len,
            self.context.clone(),
            self.cmd_queue.clone(),
            CL_MEM_READ_WRITE,
        )?)
    }
    unsafe fn new_data_uninit(&self, len: usize) -> Result<OpenCLDataHolder<T>, Self::ErrorType> {
        Ok(unsafe {
            OpenCLDataHolder::new_uninit(
                len,
                self.context.clone(),
                self.cmd_queue.clone(),
                CL_MEM_READ_WRITE,
            )?
        })
    }
    fn data_from_slice(&self, d: &[T]) -> Result<OpenCLDataHolder<T>, Self::ErrorType> {
        Ok(OpenCLDataHolder::new_from_slice(
            d,
            self.context.clone(),
            self.cmd_queue.clone(),
            CL_MEM_READ_WRITE,
        )?)
    }
    fn data_from_avec(&self, d: AVec<T>) -> Result<OpenCLDataHolder<T>, Self::ErrorType> {
        Ok(OpenCLDataHolder::new_from_slice(
            &d,
            self.context.clone(),
            self.cmd_queue.clone(),
            CL_MEM_READ_WRITE,
        )?)
    }
}

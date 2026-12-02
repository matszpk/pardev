//! This module provides data interface for host CUDA devices.

use super::*;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, CudaView, CudaViewMut};
use cudarc::driver::{DeviceRepr, ValidAsZeroBits};
use cudarc::driver::{DriverError, PinnedHostSlice};
use std::sync::Arc;

/// CUDA Data reader.
///
/// See more in [DataReader].
pub struct CudaDataReader<'a, T> {
    _holder: &'a std::marker::PhantomData<u32>,
    pinned: PinnedHostSlice<T>,
    empty: bool,
}

impl<'a, T: DeviceRepr + ValidAsZeroBits> CudaDataReader<'a, T> {
    fn new(holder: &'a CudaDataHolder<T>, range: &Range<usize>) -> Result<Self, DriverError> {
        let empty = range.is_empty();
        let xrange = if !empty { range.start..range.end } else { 0..1 };
        let mut pinned = unsafe {
            holder
                .context
                .alloc_pinned::<T>(xrange.end - xrange.start)?
        };
        let devbuf = holder.buffer.slice(xrange.clone());
        holder.stream.memcpy_dtoh(&devbuf, &mut pinned)?;
        holder.stream.synchronize()?;
        Ok(Self {
            _holder: &std::marker::PhantomData,
            pinned,
            empty,
        })
    }
}

impl<'a, T: DeviceRepr + ValidAsZeroBits> DataReader<T> for CudaDataReader<'a, T> {
    #[inline]
    fn get(&self) -> &[T] {
        if !self.empty {
            self.pinned.as_slice().unwrap()
        } else {
            &[][..]
        }
    }
}

/// CUDA Data writer.
///
/// See more in [DataWriter].
pub struct CudaDataWriter<'a, T: DeviceRepr + ValidAsZeroBits> {
    holder: &'a mut CudaDataHolder<T>,
    xrange: Range<usize>,
    pinned: PinnedHostSlice<T>,
}

impl<'a, T: DeviceRepr + ValidAsZeroBits> CudaDataWriter<'a, T> {
    fn new(holder: &'a mut CudaDataHolder<T>, range: &Range<usize>) -> Result<Self, DriverError> {
        let xrange = if !range.is_empty() {
            range.start..range.end
        } else {
            0..1
        };
        let mut pinned = unsafe {
            holder
                .context
                .alloc_pinned::<T>(xrange.end - xrange.start)?
        };
        let devbuf = holder.buffer.slice(xrange.clone());
        holder.stream.memcpy_dtoh(&devbuf, &mut pinned)?;
        holder.stream.synchronize()?;
        Ok(Self {
            holder,
            xrange: range.clone(),
            pinned,
        })
    }
}

impl<'a, T: DeviceRepr + ValidAsZeroBits> DataWriter<T> for CudaDataWriter<'a, T> {
    #[inline]
    fn get_mut(&mut self) -> &mut [T] {
        if !self.xrange.is_empty() {
            self.pinned.as_mut_slice().unwrap()
        } else {
            &mut [][..]
        }
    }
}

impl<'a, T: DeviceRepr + ValidAsZeroBits> Drop for CudaDataWriter<'a, T> {
    fn drop(&mut self) {
        if !self.xrange.is_empty() {
            let mut devbuf = self.holder.buffer.slice_mut(self.xrange.clone());
            self.holder
                .stream
                .memcpy_htod(&self.pinned, &mut devbuf)
                .unwrap();
            self.holder.stream.synchronize().unwrap();
        }
    }
}

trait CudaDHHandler<T> {
    fn dh_handle(&self) -> &CudaDataHolder<T>;
}

trait CudaDHHandlerMut<T> {
    fn dh_handle_mut(&mut self) -> &mut CudaDataHolder<T>;
}

/// CUDA Data holder.
///
/// See more in [DataHolder].
pub struct CudaDataHolder<T> {
    len: usize,
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    pub(crate) buffer: CudaSlice<T>,
    pub(crate) range: Range<usize>,
}

impl<T> CudaDataHolder<T> {
    pub fn context(&self) -> Arc<CudaContext> {
        self.context.clone()
    }
    pub fn stream(&self) -> Arc<CudaStream> {
        self.stream.clone()
    }
    pub fn set_stream(&mut self, new_stream: Arc<CudaStream>) {
        assert!(new_stream.context().cu_ctx() == self.context.cu_ctx());
        self.stream = new_stream;
    }
}

/// CUDA Data slice.
pub struct CudaDataSlice<'a, T> {
    dh: &'a CudaDataHolder<T>,
    range: Range<usize>,
}

/// Mutable CUDA Data slice.
pub struct CudaDataSliceMut<'a, T> {
    dh: &'a mut CudaDataHolder<T>,
    range: Range<usize>,
}

impl<T> CudaDHHandler<T> for CudaDataHolder<T> {
    #[inline]
    fn dh_handle(&self) -> &CudaDataHolder<T> {
        self
    }
}

impl<T> CudaDHHandlerMut<T> for CudaDataHolder<T> {
    #[inline]
    fn dh_handle_mut(&mut self) -> &mut CudaDataHolder<T> {
        self
    }
}

impl<'a, T> CudaDHHandler<T> for CudaDataSlice<'a, T> {
    #[inline]
    fn dh_handle(&self) -> &CudaDataHolder<T> {
        &self.dh
    }
}

impl<'a, T> CudaDHHandler<T> for CudaDataSliceMut<'a, T> {
    #[inline]
    fn dh_handle(&self) -> &CudaDataHolder<T> {
        &self.dh
    }
}

impl<'a, T> CudaDHHandlerMut<T> for CudaDataSliceMut<'a, T> {
    #[inline]
    fn dh_handle_mut(&mut self) -> &mut CudaDataHolder<T> {
        &mut self.dh
    }
}

/// Interface to get CUDA view (slice).
pub trait CudaDataSliceHandler<T> {
    /// Returns CUDA slice.
    unsafe fn slice(&self) -> CudaView<'_, T>;
}
/// Interface to get mutable CUDA view (slice).
pub trait CudaDataSliceHandlerMut<T> {
    /// Returns mutable CUDA slice.
    unsafe fn slice_mut(&mut self) -> CudaViewMut<'_, T>;
}

impl<T: DeviceRepr + ValidAsZeroBits> CudaDataHolder<T> {
    pub fn new(
        len: usize,
        context: Arc<CudaContext>,
        stream: Arc<CudaStream>,
    ) -> Result<CudaDataHolder<T>, DriverError> {
        assert_ne!(len, 0);
        let buffer = stream.alloc_zeros::<T>(len)?;
        Ok(Self {
            len,
            context,
            stream,
            buffer,
            range: 0..len,
        })
    }
    pub unsafe fn new_uninit(
        len: usize,
        context: Arc<CudaContext>,
        stream: Arc<CudaStream>,
    ) -> Result<CudaDataHolder<T>, DriverError> {
        assert_ne!(len, 0);
        let buffer = unsafe { stream.alloc::<T>(len)? };
        Ok(Self {
            len,
            context,
            stream,
            buffer,
            range: 0..len,
        })
    }
    pub fn new_from_slice(
        data: &[T],
        context: Arc<CudaContext>,
        stream: Arc<CudaStream>,
    ) -> Result<CudaDataHolder<T>, DriverError> {
        let len = data.len();
        assert_ne!(len, 0);
        let buffer = stream.clone_htod(data)?;
        Ok(Self {
            len,
            context,
            stream,
            buffer,
            range: 0..len,
        })
    }

    pub unsafe fn whole_slice(&self) -> &CudaSlice<T> {
        &self.buffer
    }
    pub unsafe fn whole_slice_mut(&mut self) -> &mut CudaSlice<T> {
        &mut self.buffer
    }
}

impl<T> CudaDataSliceHandler<T> for CudaDataHolder<T> {
    unsafe fn slice(&self) -> CudaView<'_, T> {
        self.buffer.slice(self.range.clone())
    }
}
impl<T> CudaDataSliceHandlerMut<T> for CudaDataHolder<T> {
    unsafe fn slice_mut(&mut self) -> CudaViewMut<'_, T> {
        self.buffer.slice_mut(self.range.clone())
    }
}

impl<T> CudaDataSliceHandler<T> for CudaDataSlice<'_, T> {
    unsafe fn slice(&self) -> CudaView<'_, T> {
        self.dh.buffer.slice(self.range.clone())
    }
}

impl<T> CudaDataSliceHandler<T> for CudaDataSliceMut<'_, T> {
    unsafe fn slice(&self) -> CudaView<'_, T> {
        self.dh.buffer.slice(self.range.clone())
    }
}
impl<T> CudaDataSliceHandlerMut<T> for CudaDataSliceMut<'_, T> {
    unsafe fn slice_mut(&mut self) -> CudaViewMut<'_, T> {
        self.dh.buffer.slice_mut(self.range.clone())
    }
}

const FILL_BUFFER_LEN: usize = 1024 * 100;

impl<'a, T: Copy + Default + DeviceRepr + ValidAsZeroBits + 'a>
    DataMap<'a, T, CudaDataReader<'a, T>> for CudaDataSlice<'a, T>
{
    type ErrorType = DriverError;
    fn get(&'a self) -> Result<CudaDataReader<'a, T>, DriverError> {
        let range = self.range();
        CudaDataReader::new(self.dh_handle(), &range)
    }
}

impl<'a, T: Copy + Default + DeviceRepr + ValidAsZeroBits + 'a>
    DataMap<'a, T, CudaDataReader<'a, T>> for CudaDataSliceMut<'a, T>
{
    type ErrorType = DriverError;
    fn get(&'a self) -> Result<CudaDataReader<'a, T>, DriverError> {
        let range = self.range();
        CudaDataReader::new(self.dh_handle(), &range)
    }
}

impl<'a, T: Copy + Default + DeviceRepr + ValidAsZeroBits + 'a>
    DataMap<'a, T, CudaDataReader<'a, T>> for CudaDataHolder<T>
{
    type ErrorType = DriverError;
    fn get(&'a self) -> Result<CudaDataReader<'a, T>, DriverError> {
        let range = self.range();
        CudaDataReader::new(self.dh_handle(), &range)
    }
}

impl<'a, T: Copy + Default + DeviceRepr + ValidAsZeroBits> DataSlice<T> for CudaDataSlice<'a, T> {
    type ErrorType = DriverError;
    #[inline]
    fn len(&self) -> usize {
        let range = self.range();
        range.end - range.start
    }
    fn process<F, Out>(&self, mut f: F) -> Result<Out, DriverError>
    where
        F: FnMut(&[T]) -> Out,
    {
        let range = self.range();
        let r = CudaDataReader::new(self.dh_handle(), &range)?;
        Ok(f(r.get()))
    }
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), DriverError> {
        let range = self.range();
        let dh = self.dh_handle();
        assert_eq!(data.len(), range.end - range.start);
        let view = dh.buffer.slice(range.clone());
        dh.stream.memcpy_dtoh(&view, data)?;
        dh.stream.synchronize()?;
        Ok(())
    }
    fn index(&self, pos: usize) -> Result<T, DriverError> {
        let range = self.range();
        let dh = self.dh_handle();
        assert!(pos < self.len());
        let mut out = [T::default()];
        let view = dh.buffer.slice(range.start + pos..range.start + pos + 1);
        dh.stream.memcpy_dtoh(&view, &mut out)?;
        dh.stream.synchronize()?;
        Ok(out[0])
    }
}

impl<'a, T: Copy + Default + DeviceRepr + ValidAsZeroBits> DataSlice<T>
    for CudaDataSliceMut<'a, T>
{
    type ErrorType = DriverError;
    #[inline]
    fn len(&self) -> usize {
        let range = self.range();
        range.end - range.start
    }
    fn process<F, Out>(&self, mut f: F) -> Result<Out, DriverError>
    where
        F: FnMut(&[T]) -> Out,
    {
        let range = self.range();
        let r = CudaDataReader::new(self.dh_handle(), &range)?;
        Ok(f(r.get()))
    }
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), DriverError> {
        let range = self.range();
        let dh = self.dh_handle();
        assert_eq!(data.len(), range.end - range.start);
        let view = dh.buffer.slice(range.clone());
        dh.stream.memcpy_dtoh(&view, data)?;
        dh.stream.synchronize()?;
        Ok(())
    }
    fn index(&self, pos: usize) -> Result<T, DriverError> {
        let range = self.range();
        let dh = self.dh_handle();
        assert!(pos < self.len());
        let mut out = [T::default()];
        let view = dh.buffer.slice(range.start + pos..range.start + pos + 1);
        dh.stream.memcpy_dtoh(&view, &mut out)?;
        dh.stream.synchronize()?;
        Ok(out[0])
    }
}

impl<T: Copy + Default + DeviceRepr + ValidAsZeroBits> DataSlice<T> for CudaDataHolder<T> {
    type ErrorType = DriverError;
    #[inline]
    fn len(&self) -> usize {
        let range = self.range();
        range.end - range.start
    }
    fn process<F, Out>(&self, mut f: F) -> Result<Out, DriverError>
    where
        F: FnMut(&[T]) -> Out,
    {
        let range = self.range();
        let r = CudaDataReader::new(self.dh_handle(), &range)?;
        Ok(f(r.get()))
    }
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), DriverError> {
        let range = self.range();
        let dh = self.dh_handle();
        assert_eq!(data.len(), range.end - range.start);
        let view = dh.buffer.slice(range.clone());
        dh.stream.memcpy_dtoh(&view, data)?;
        dh.stream.synchronize()?;
        Ok(())
    }
    fn index(&self, pos: usize) -> Result<T, DriverError> {
        let range = self.range();
        let dh = self.dh_handle();
        assert!(pos < self.len());
        let mut out = [T::default()];
        let view = dh.buffer.slice(range.start + pos..range.start + pos + 1);
        dh.stream.memcpy_dtoh(&view, &mut out)?;
        dh.stream.synchronize()?;
        Ok(out[0])
    }
}

impl<'a, T: Copy + DeviceRepr + ValidAsZeroBits> DataMapMut<'a, T, CudaDataWriter<'a, T>>
    for CudaDataSliceMut<'a, T>
{
    type ErrorType = DriverError;
    fn get_mut(&'a mut self) -> Result<CudaDataWriter<'a, T>, DriverError> {
        let range = self.range();
        CudaDataWriter::new(self.dh_handle_mut(), &range)
    }
}

impl<'a, T: Copy + DeviceRepr + ValidAsZeroBits> DataMapMut<'a, T, CudaDataWriter<'a, T>>
    for CudaDataHolder<T>
{
    type ErrorType = DriverError;
    fn get_mut(&'a mut self) -> Result<CudaDataWriter<'a, T>, DriverError> {
        let range = self.range();
        CudaDataWriter::new(self.dh_handle_mut(), &range)
    }
}

impl<'a, T: Copy + DeviceRepr + ValidAsZeroBits> DataSliceMut<T> for CudaDataSliceMut<'a, T> {
    type ErrorType = DriverError;
    fn process_mut<F, Out>(&mut self, mut f: F) -> Result<Out, DriverError>
    where
        F: FnMut(&mut [T]) -> Out,
    {
        let range = self.range();
        let mut w = CudaDataWriter::new(self.dh_handle_mut(), &range)?;
        Ok(f(w.get_mut()))
    }
    fn copy_from_slice(&mut self, data: &[T]) -> Result<(), DriverError> {
        let range = self.range();
        let dh = self.dh_handle_mut();
        assert_eq!(data.len(), range.end - range.start);
        let mut view = dh.buffer.slice_mut(range.clone());
        dh.stream.memcpy_htod(data, &mut view)?;
        dh.stream.synchronize()?;
        Ok(())
    }
    fn fill(&mut self, value: T) -> Result<(), DriverError> {
        let range = self.range();
        let len = range.end - range.start;
        let dh = self.dh_handle_mut();
        let pinned_len = std::cmp::min(len, FILL_BUFFER_LEN);
        let mut pinned = unsafe { dh.context.alloc_pinned::<T>(pinned_len)? };
        {
            let f = pinned.as_mut_slice()?;
            f.fill(value);
        }
        for start in range.clone().step_by(FILL_BUFFER_LEN) {
            let (endx, ov) = start.overflowing_add(FILL_BUFFER_LEN);
            let end = if ov {
                range.end
            } else {
                std::cmp::min(endx, range.end)
            };
            let r1 = start..end;
            let mut view = dh.buffer.slice_mut(r1.clone());
            if pinned_len == r1.len() {
                dh.stream.memcpy_htod(&pinned, &mut view)?;
            } else {
                let pinned_s = pinned.as_slice()?;
                dh.stream.memcpy_htod(&pinned_s[0..r1.len()], &mut view)?;
            }
            dh.stream.synchronize()?;
        }
        Ok(())
    }
}

impl<T: Copy + DeviceRepr + ValidAsZeroBits> DataSliceMut<T> for CudaDataHolder<T> {
    type ErrorType = DriverError;
    fn process_mut<F, Out>(&mut self, mut f: F) -> Result<Out, DriverError>
    where
        F: FnMut(&mut [T]) -> Out,
    {
        let range = self.range();
        let mut w = CudaDataWriter::new(self.dh_handle_mut(), &range)?;
        Ok(f(w.get_mut()))
    }
    fn copy_from_slice(&mut self, data: &[T]) -> Result<(), DriverError> {
        let range = self.range();
        let dh = self.dh_handle_mut();
        assert_eq!(data.len(), range.end - range.start);
        let mut view = dh.buffer.slice_mut(range.clone());
        dh.stream.memcpy_htod(data, &mut view)?;
        dh.stream.synchronize()?;
        Ok(())
    }
    fn fill(&mut self, value: T) -> Result<(), DriverError> {
        let range = self.range();
        let len = range.end - range.start;
        let dh = self.dh_handle_mut();
        let pinned_len = std::cmp::min(len, FILL_BUFFER_LEN);
        let mut pinned = unsafe { dh.context.alloc_pinned::<T>(pinned_len)? };
        {
            let f = pinned.as_mut_slice()?;
            f.fill(value);
        }
        for start in range.clone().step_by(FILL_BUFFER_LEN) {
            let (endx, ov) = start.overflowing_add(FILL_BUFFER_LEN);
            let end = if ov {
                range.end
            } else {
                std::cmp::min(endx, range.end)
            };
            let r1 = start..end;
            let mut view = dh.buffer.slice_mut(r1.clone());
            if pinned_len == r1.len() {
                dh.stream.memcpy_htod(&pinned, &mut view)?;
            } else {
                let pinned_s = pinned.as_slice()?;
                dh.stream.memcpy_htod(&pinned_s[0..r1.len()], &mut view)?;
            }
            dh.stream.synchronize()?;
        }
        Ok(())
    }
}

impl<T: Default + Copy + DeviceRepr + ValidAsZeroBits> DataHolder<T> for CudaDataHolder<T> {
    type ErrorType = DriverError;
    fn copy(&self) -> Result<Self, DriverError> {
        let view = self.buffer.slice(self.range.clone());
        let newbuffer = self.stream.clone_dtod(&view)?;
        let len = self.len();
        assert_ne!(len, 0);
        Ok(Self {
            len,
            context: self.context.clone(),
            stream: self.stream.clone(),
            buffer: newbuffer,
            range: 0..len,
        })
    }
    fn release(self) -> Result<AVec<T>, DriverError> {
        let mut out = avec![[SAFE_ALIGN]| T::default(); self.len()];
        let view = self.buffer.slice(self.range.clone());
        let outslice = out.as_mut_slice();
        self.stream.memcpy_dtoh(&view, outslice)?;
        self.stream.synchronize()?;
        Ok(out)
    }
    fn free(self) {}
}

impl<'a, T: Default + Copy + DeviceRepr + ValidAsZeroBits>
    DataSliceCreator<'a, T, CudaDataSlice<'a, T>, CudaDataSliceMut<'a, T>> for CudaDataHolder<T>
{
    /// Get data slice.
    fn data_slice(&'a self, range: Range<usize>) -> CudaDataSlice<'a, T> {
        let range = std::cmp::min(self.buffer.len(), range.start)
            ..std::cmp::min(self.buffer.len(), range.end);
        CudaDataSlice { dh: self, range }
    }
    /// Get data slice mut.
    fn data_slice_mut(&'a mut self, range: Range<usize>) -> CudaDataSliceMut<'a, T> {
        let range = std::cmp::min(self.buffer.len(), range.start)
            ..std::cmp::min(self.buffer.len(), range.end);
        CudaDataSliceMut { dh: self, range }
    }
}

impl<T> RangedData for CudaDataHolder<T> {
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

impl<'a, T> RangedData for CudaDataSlice<'a, T> {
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

impl<'a, T> RangedData for CudaDataSliceMut<'a, T> {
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

/// CUDA Data reader for u32 elements.
pub type CudaDataReader32<'a> = CudaDataReader<'a, u32>;
/// CUDA Data writer for u32 elements.
pub type CudaDataWriter32<'a> = CudaDataWriter<'a, u32>;
/// CUDA Data holder for u32 elements.
pub type CudaDataHolder32 = CudaDataHolder<u32>;
/// CUDA Data slice for u32 elements.
pub type CudaDataSlice32<'a> = CudaDataSlice<'a, u32>;
/// Mutable CUDA Data slice for u32 elements.
pub type CudaDataSliceMut32<'a> = CudaDataSliceMut<'a, u32>;

/// CUDA Data reader for u64 elements.
pub type CudaDataReader64<'a> = CudaDataReader<'a, u64>;
/// CUDA Data writer for u64 elements.
pub type CudaDataWriter64<'a> = CudaDataWriter<'a, u64>;
/// CUDA Data holder for u64 elements.
pub type CudaDataHolder64 = CudaDataHolder<u64>;
/// CUDA Data slice for u64 elements.
pub type CudaDataSlice64<'a> = CudaDataSlice<'a, u64>;
/// Mutable CUDA Data slice for u64 elements.
pub type CudaDataSliceMut64<'a> = CudaDataSliceMut<'a, u64>;

// Device object

#[derive(Clone)]
pub struct CudaDeviceObject {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
}

impl CudaDeviceObject {
    /// Creates device object from CUDA device ordinal.
    pub fn new(device_ordinal: usize) -> Result<Self, DriverError> {
        let context = CudaContext::new(device_ordinal)?;
        Self::new_from_context(context)
    }
    /// Creates device object from CUDA context.
    pub fn new_from_context(context: Arc<CudaContext>) -> Result<Self, DriverError> {
        // behaviour like in OpenCL
        let stream = context.new_stream()?;
        Ok(Self { context, stream })
    }
    /// Creates device object from CUDA context and CUDA stream.
    pub fn new_from_context_and_stream(
        context: Arc<CudaContext>,
        stream: Arc<CudaStream>,
    ) -> Result<Self, DriverError> {
        assert!(stream.context().cu_ctx() == context.cu_ctx());
        Ok(Self { context, stream })
    }

    /// Returns CUDA context.
    pub fn context(&self) -> Arc<CudaContext> {
        self.context.clone()
    }
    /// Returns CUDA stream.
    pub fn stream(&self) -> Arc<CudaStream> {
        self.stream.clone()
    }
}

impl DeviceObject for CudaDeviceObject {}

impl<T: Default + Copy + DeviceRepr + ValidAsZeroBits> DataCreator<T, CudaDataHolder<T>>
    for CudaDeviceObject
{
    type ErrorType = DriverError;
    fn new_data(&self, len: usize) -> Result<CudaDataHolder<T>, Self::ErrorType> {
        Ok(CudaDataHolder::new(
            len,
            self.context.clone(),
            self.stream.clone(),
        )?)
    }
    unsafe fn new_data_uninit(&self, len: usize) -> Result<CudaDataHolder<T>, Self::ErrorType> {
        Ok(unsafe { CudaDataHolder::new_uninit(len, self.context.clone(), self.stream.clone())? })
    }
    fn data_from_slice(&self, d: &[T]) -> Result<CudaDataHolder<T>, Self::ErrorType> {
        Ok(CudaDataHolder::new_from_slice(
            d,
            self.context.clone(),
            self.stream.clone(),
        )?)
    }
    fn data_from_avec(&self, d: AVec<T>) -> Result<CudaDataHolder<T>, Self::ErrorType> {
        Ok(CudaDataHolder::new_from_slice(
            &d,
            self.context.clone(),
            self.stream.clone(),
        )?)
    }
}

//! This module provides data interface for host CPU.

use super::*;

use std::convert::Infallible;

const SAFE_ALIGN: usize = 256;

// CPU Data Handler

/// CPU Data reader.
///
/// See more in [DataReader].
pub struct CPUDataReader<'a, T> {
    buffer: &'a [T],
}

impl<'a, T> DataReader<T> for CPUDataReader<'a, T> {
    #[inline]
    fn get(&self) -> &[T] {
        self.buffer
    }
}

/// CPU Data writer.
///
/// See more in [DataWriter].
pub struct CPUDataWriter<'a, T> {
    buffer: &'a mut [T],
}

impl<'a, T> DataWriter<T> for CPUDataWriter<'a, T> {
    #[inline]
    fn get_mut(&mut self) -> &mut [T] {
        self.buffer
    }
}

trait CPUBuffer<T> {
    fn buffer(&self) -> &AVec<T>;
}

trait CPUBufferMut<T> {
    fn buffer_mut(&mut self) -> &mut AVec<T>;
}

/// CPU Data holder.
///
/// See more in [DataHolder].
pub struct CPUDataHolder<T> {
    buffer: AVec<T>,
    range: Range<usize>,
}

/// CPU Data slice.
pub struct CPUDataSlice<'a, T> {
    dh: &'a CPUDataHolder<T>,
    range: Range<usize>,
}

/// Mutable CPU Data slice.
pub struct CPUDataSliceMut<'a, T> {
    dh: &'a mut CPUDataHolder<T>,
    range: Range<usize>,
}

impl<T> CPUBuffer<T> for CPUDataHolder<T> {
    #[inline]
    fn buffer(&self) -> &AVec<T> {
        &self.buffer
    }
}

impl<T> CPUBufferMut<T> for CPUDataHolder<T> {
    #[inline]
    fn buffer_mut(&mut self) -> &mut AVec<T> {
        &mut self.buffer
    }
}

impl<'a, T> CPUBuffer<T> for CPUDataSlice<'a, T> {
    #[inline]
    fn buffer(&self) -> &AVec<T> {
        &self.dh.buffer
    }
}

impl<'a, T> CPUBuffer<T> for CPUDataSliceMut<'a, T> {
    #[inline]
    fn buffer(&self) -> &AVec<T> {
        &self.dh.buffer
    }
}

impl<'a, T> CPUBufferMut<T> for CPUDataSliceMut<'a, T> {
    #[inline]
    fn buffer_mut(&mut self) -> &mut AVec<T> {
        &mut self.dh.buffer
    }
}

impl<T: Copy + Default> CPUDataHolder<T> {
    /// Creates new CPU data holder with data from vector.
    #[inline]
    pub fn new(len: usize) -> Self {
        assert_ne!(0, len);
        Self {
            buffer: avec![[SAFE_ALIGN]| T::default(); len],
            range: 0..len,
        }
    }
    #[inline]
    pub fn new_from_avec(data: AVec<T>) -> Self {
        let len = data.len();
        assert_ne!(0, len);
        Self {
            buffer: data,
            range: 0..len,
        }
    }
    /// Creates new CPU data holder with data from slice.
    pub fn new_from_slice(data: &[T]) -> Self {
        let len = data.len();
        assert_ne!(0, len);
        Self {
            buffer: AVec::from_slice(SAFE_ALIGN, data),
            range: 0..len,
        }
    }
}

impl<T: Copy + Default, CD: CPUBuffer<T> + RangedData> DataHostReader<T> for CD {
    fn host_get(&self) -> &[T] {
        &self.buffer()[self.range()]
    }
}

impl<'a, T: Copy + Default> DataMap<'a, T, CPUDataReader<'a, T>> for CPUDataSlice<'a, T> {
    type ErrorType = Infallible;
    fn get(&'a self) -> Result<CPUDataReader<'a, T>, Infallible> {
        Ok(CPUDataReader {
            buffer: &self.buffer()[self.range()],
        })
    }
}

impl<'a, T: Copy + Default> DataMap<'a, T, CPUDataReader<'a, T>> for CPUDataSliceMut<'a, T> {
    type ErrorType = Infallible;
    fn get(&'a self) -> Result<CPUDataReader<'a, T>, Infallible> {
        Ok(CPUDataReader {
            buffer: &self.buffer()[self.range()],
        })
    }
}

impl<'a, T: Copy + Default> DataMap<'a, T, CPUDataReader<'a, T>> for CPUDataHolder<T> {
    type ErrorType = Infallible;
    fn get(&'a self) -> Result<CPUDataReader<'a, T>, Infallible> {
        Ok(CPUDataReader {
            buffer: &self.buffer()[self.range()],
        })
    }
}

impl<'a, T: Copy + Default> DataSlice<T> for CPUDataSlice<'a, T> {
    type ErrorType = Infallible;
    #[inline]
    fn len(&self) -> usize {
        let range = self.range();
        range.end - range.start
    }
    fn process<F, Out>(&self, mut f: F) -> Result<Out, Infallible>
    where
        F: FnMut(&[T]) -> Out,
    {
        Ok(f(&self.buffer()[self.range()]))
    }
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), Infallible> {
        data.copy_from_slice(&self.buffer()[self.range()]);
        Ok(())
    }
    fn index(&self, pos: usize) -> Result<T, Infallible> {
        assert!(pos < self.len());
        Ok(self.buffer()[self.range().start + pos])
    }
}

impl<'a, T: Copy + Default> DataSlice<T> for CPUDataSliceMut<'a, T> {
    type ErrorType = Infallible;
    #[inline]
    fn len(&self) -> usize {
        let range = self.range();
        range.end - range.start
    }
    fn process<F, Out>(&self, mut f: F) -> Result<Out, Infallible>
    where
        F: FnMut(&[T]) -> Out,
    {
        Ok(f(&self.buffer()[self.range()]))
    }
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), Infallible> {
        data.copy_from_slice(&self.buffer()[self.range()]);
        Ok(())
    }
    fn index(&self, pos: usize) -> Result<T, Infallible> {
        assert!(pos < self.len());
        Ok(self.buffer()[self.range().start + pos])
    }
}

impl<T: Copy + Default> DataSlice<T> for CPUDataHolder<T> {
    type ErrorType = Infallible;
    #[inline]
    fn len(&self) -> usize {
        let range = self.range();
        range.end - range.start
    }
    fn process<F, Out>(&self, mut f: F) -> Result<Out, Infallible>
    where
        F: FnMut(&[T]) -> Out,
    {
        Ok(f(&self.buffer()[self.range()]))
    }
    fn copy_to_slice(&self, data: &mut [T]) -> Result<(), Infallible> {
        data.copy_from_slice(&self.buffer()[self.range()]);
        Ok(())
    }
    fn index(&self, pos: usize) -> Result<T, Infallible> {
        assert!(pos < self.len());
        Ok(self.buffer()[self.range().start + pos])
    }
}

impl<T: Copy + Default, CD: CPUBufferMut<T> + RangedData> DataHostWriter<T> for CD {
    fn host_get_mut(&mut self) -> &mut [T] {
        let r = self.range();
        &mut self.buffer_mut()[r]
    }
}

impl<'a, T: Copy + Default> DataMapMut<'a, T, CPUDataWriter<'a, T>> for CPUDataSliceMut<'a, T> {
    type ErrorType = Infallible;
    fn get_mut(&'a mut self) -> Result<CPUDataWriter<'a, T>, Infallible> {
        let r = self.range();
        Ok(CPUDataWriter {
            buffer: &mut self.buffer_mut()[r],
        })
    }
}

impl<'a, T: Copy + Default> DataMapMut<'a, T, CPUDataWriter<'a, T>> for CPUDataHolder<T> {
    type ErrorType = Infallible;
    fn get_mut(&'a mut self) -> Result<CPUDataWriter<'a, T>, Infallible> {
        let r = self.range();
        Ok(CPUDataWriter {
            buffer: &mut self.buffer_mut()[r],
        })
    }
}

impl<'a, T: Copy + Default> DataSliceMut<T> for CPUDataSliceMut<'a, T> {
    type ErrorType = Infallible;
    fn process_mut<F, Out>(&mut self, mut f: F) -> Result<Out, Infallible>
    where
        F: FnMut(&mut [T]) -> Out,
    {
        let r = self.range();
        Ok(f(&mut self.buffer_mut()[r]))
    }
    fn copy_from_slice(&mut self, data: &[T]) -> Result<(), Infallible> {
        let r = self.range();
        self.buffer_mut()[r].copy_from_slice(data);
        Ok(())
    }
    fn fill(&mut self, value: T) -> Result<(), Infallible> {
        let r = self.range();
        self.buffer_mut()[r].fill(value);
        Ok(())
    }
}

impl<T: Copy + Default> DataSliceMut<T> for CPUDataHolder<T> {
    type ErrorType = Infallible;
    fn process_mut<F, Out>(&mut self, mut f: F) -> Result<Out, Infallible>
    where
        F: FnMut(&mut [T]) -> Out,
    {
        let r = self.range();
        Ok(f(&mut self.buffer_mut()[r]))
    }
    fn copy_from_slice(&mut self, data: &[T]) -> Result<(), Infallible> {
        let r = self.range();
        self.buffer_mut()[r].copy_from_slice(data);
        Ok(())
    }
    fn fill(&mut self, value: T) -> Result<(), Infallible> {
        let r = self.range();
        self.buffer_mut()[r].fill(value);
        Ok(())
    }
}

impl<T: Copy + Default> DataHolder<T> for CPUDataHolder<T> {
    type ErrorType = Infallible;
    fn copy(&self) -> Result<Self, Infallible> {
        assert!(!self.range.is_empty());
        Ok(Self::new_from_slice(&self.buffer[self.range.clone()]))
    }
    fn release(self) -> Result<AVec<T>, Infallible> {
        if self.range.start == 0 && self.range.end == self.buffer.len() {
            Ok(self.buffer)
        } else {
            Ok(AVec::from_slice(
                SAFE_ALIGN,
                &self.buffer[self.range.clone()],
            ))
        }
    }
    fn free(self) {}
}

impl<'a, T: Copy + Default> DataSliceCreator<'a, T, CPUDataSlice<'a, T>, CPUDataSliceMut<'a, T>>
    for CPUDataHolder<T>
{
    /// Get data slice.
    fn data_slice(&'a self, range: Range<usize>) -> CPUDataSlice<'a, T> {
        let range = std::cmp::min(self.buffer.len(), range.start)
            ..std::cmp::min(self.buffer.len(), range.end);
        CPUDataSlice { dh: self, range }
    }
    /// Get data slice mut.
    fn data_slice_mut(&'a mut self, range: Range<usize>) -> CPUDataSliceMut<'a, T> {
        let range = std::cmp::min(self.buffer.len(), range.start)
            ..std::cmp::min(self.buffer.len(), range.end);
        CPUDataSliceMut { dh: self, range }
    }
}

impl<T: Copy + Default> RangedData for CPUDataHolder<T> {
    fn set_range(&mut self, range: Range<usize>) {
        self.range = std::cmp::min(self.buffer.len(), range.start)
            ..std::cmp::min(self.buffer.len(), range.end);
        if self.range.start >= self.range.end {
            self.range = 0..0;
        }
    }
    fn range(&self) -> Range<usize> {
        self.range.clone()
    }
}

impl<'a, T: Copy + Default> RangedData for CPUDataSlice<'a, T> {
    fn set_range(&mut self, range: Range<usize>) {
        self.range = std::cmp::min(self.dh.buffer.len(), range.start)
            ..std::cmp::min(self.dh.buffer.len(), range.end);
        if self.range.start >= self.range.end {
            self.range = 0..0;
        }
    }
    fn range(&self) -> Range<usize> {
        self.range.clone()
    }
}

impl<'a, T: Copy + Default> RangedData for CPUDataSliceMut<'a, T> {
    fn set_range(&mut self, range: Range<usize>) {
        self.range = std::cmp::min(self.dh.buffer.len(), range.start)
            ..std::cmp::min(self.dh.buffer.len(), range.end);
        if self.range.start >= self.range.end {
            self.range = 0..0;
        }
    }
    fn range(&self) -> Range<usize> {
        self.range.clone()
    }
}

/// CPU Data reader for u32 elements.
pub type CPUDataReader32<'a> = CPUDataReader<'a, u32>;
/// CPU Data writer for u32 elements.
pub type CPUDataWriter32<'a> = CPUDataWriter<'a, u32>;
/// CPU Data holder for u32 elements.
pub type CPUDataHolder32 = CPUDataHolder<u32>;
/// CPU Data slice for u32 elements.
pub type CPUDataSlice32<'a> = CPUDataSlice<'a, u32>;
/// Mutable CPU Data slice for u32 elements.
pub type CPUDataSliceMut32<'a> = CPUDataSliceMut<'a, u32>;

/// CPU Data reader for u64 elements.
pub type CPUDataReader64<'a> = CPUDataReader<'a, u64>;
/// CPU Data writer for u64 elements.
pub type CPUDataWriter64<'a> = CPUDataWriter<'a, u64>;
/// CPU Data holder for u64 elements.
pub type CPUDataHolder64 = CPUDataHolder<u64>;
/// CPU Data slice for u64 elements.
pub type CPUDataSlice64<'a> = CPUDataSlice<'a, u64>;
/// Mutable CPU Data slice for u64 elements.
pub type CPUDataSliceMut64<'a> = CPUDataSliceMut<'a, u64>;

/// CPU device object.
#[derive(Clone)]
pub struct CPUDeviceObject {}

impl DeviceObject for CPUDeviceObject {}

impl<T: Copy + Default> DataCreator<T, CPUDataHolder<T>> for CPUDeviceObject {
    type ErrorType = Infallible;
    fn new_data(&self, len: usize) -> Result<CPUDataHolder<T>, Self::ErrorType> {
        Ok(CPUDataHolder::<T>::new(len))
    }
    unsafe fn new_data_uninit(&self, len: usize) -> Result<CPUDataHolder<T>, Self::ErrorType> {
        Ok(CPUDataHolder::<T>::new(len))
    }
    fn data_from_slice(&self, d: &[T]) -> Result<CPUDataHolder<T>, Self::ErrorType> {
        Ok(CPUDataHolder::<T>::new_from_slice(d))
    }
    fn data_from_avec(&self, d: AVec<T>) -> Result<CPUDataHolder<T>, Self::ErrorType> {
        Ok(CPUDataHolder::<T>::new_from_avec(d))
    }
}

#[cfg(feature = "opencl")]
mod tests {
    use pardev::opencl::*;
    use pardev::*;

    use opencl3::command_queue::CommandQueue;
    use opencl3::context::Context;
    use opencl3::device::{CL_DEVICE_TYPE_GPU, Device, get_all_devices};
    use opencl3::memory::CL_MEM_READ_WRITE;
    use opencl3::types::CL_BLOCKING;

    use std::sync::Arc;

    #[test]
    fn test_opencl_data_holder_32() {
        let config_num: usize = 0;
        let device = Device::new(*get_all_devices(CL_DEVICE_TYPE_GPU).unwrap().get(0).unwrap());
        let ctx = Arc::new(Context::from_device(&device).unwrap());
        let cmd_queue =
            unsafe { Arc::new(CommandQueue::create(&ctx, ctx.default_device(), 0).unwrap()) };
        let mut data =
            OpenCLDataHolder32::new(10, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE).unwrap();
        {
            let mut wr = data.get_mut().unwrap();
            for (i, x) in wr.get_mut().iter_mut().enumerate() {
                *x = u32::try_from(i * 111).unwrap();
            }
        }
        {
            let rd = data.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u32::try_from(i * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        {
            let mut out = vec![0u32; 10];
            unsafe {
                cmd_queue
                    .enqueue_read_buffer(data.buffer(), CL_BLOCKING, 0, &mut out, &[])
                    .unwrap();
            }
            for (i, x) in out.into_iter().enumerate() {
                assert_eq!(
                    u32::try_from(i * 111).unwrap(),
                    x,
                    "2: {} {}",
                    config_num,
                    i
                );
            }
        }
        data.set_range(2..8);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 6);
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u32::try_from((i + 2) * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        {
            let mut rd = data.get_mut().unwrap();
            assert_eq!(rd.get_mut().len(), 6);
            for (i, x) in rd.get_mut().iter().enumerate() {
                assert_eq!(
                    u32::try_from((i + 2) * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        data.set_range_from(3..);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 7);
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u32::try_from((i + 3) * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        {
            let mut rd = data.get_mut().unwrap();
            assert_eq!(rd.get_mut().len(), 7);
            for (i, x) in rd.get_mut().iter().enumerate() {
                assert_eq!(
                    u32::try_from((i + 3) * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        data.set_range(7..2);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 0);
        }
        {
            let mut rd = data.get_mut().unwrap();
            assert_eq!(rd.get_mut().len(), 0);
        }

        // test new from slice
        let array = [3, 5, 2, 11, 581, 521];
        let mut data = OpenCLDataHolder32::new_from_slice(
            &array[..],
            ctx.clone(),
            cmd_queue.clone(),
            CL_MEM_READ_WRITE,
        )
        .unwrap();
        {
            let rd = data.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(array[i], *x, "1: {} {}", config_num, i);
            }
        }

        // test copy
        let data2 = data.copy().unwrap();
        {
            let rd = data2.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(array[i], *x, "1: {} {}", config_num, i);
            }
        }
        // test copy of range
        data.set_range(1..5);
        let data2 = data.copy().unwrap();
        {
            assert_eq!(data2.len(), 4);
            let rd = data2.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(array[i + 1], *x, "1: {} {}", config_num, i);
            }
        }

        // process tests
        let mut data =
            OpenCLDataHolder32::new(10, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE).unwrap();
        {
            let mut wr = data.get_mut().unwrap();
            for (i, x) in wr.get_mut().iter_mut().enumerate() {
                *x = u32::try_from(i * 337).unwrap();
            }
        }
        assert!(
            data.process(|d| {
                d.iter()
                    .enumerate()
                    .all(|(i, v)| *v == u32::try_from(i * 337).unwrap())
            })
            .unwrap()
        );
        // process_mut tests
        data.process_mut(|d| {
            for (i, v) in d.iter_mut().enumerate() {
                *v *= 7 * u32::try_from(i).unwrap();
            }
        })
        .unwrap();
        {
            let rd = data.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u32::try_from(7 * 337 * i * i).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        data.set_range(1..7);
        assert!(
            data.process(|d| {
                d.iter()
                    .enumerate()
                    .all(|(i, v)| *v == u32::try_from((i + 1) * (i + 1) * 7 * 337).unwrap())
            })
            .unwrap()
        );
        data.set_range(2..8);
        data.process_mut(|d| {
            for (i, v) in d.iter_mut().enumerate() {
                *v += 5 * u32::try_from(i).unwrap()
            }
        })
        .unwrap();
        data.set_range_from(0..);
        {
            let rd = data.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                let mut exp = u32::try_from(7 * 337 * i * i).unwrap();
                if i >= 2 && i < 8 {
                    exp += 5 * u32::try_from(i - 2).unwrap()
                }
                assert_eq!(exp, *x, "1: {} {}", config_num, i);
            }
        }

        // copy from/to slice
        let mut data = OpenCLDataHolder32::new_from_slice(
            &(10..110).collect::<Vec<_>>(),
            ctx.clone(),
            cmd_queue.clone(),
            CL_MEM_READ_WRITE,
        )
        .unwrap();
        data.set_range(2..93);
        let mut cp = vec![0u32; 93 - 2];
        data.copy_to_slice(&mut cp).unwrap();
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 93 - 2);
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u32::try_from(10 + 2 + i).unwrap(),
                    *x,
                    "d1: {} {}",
                    config_num,
                    i
                );
            }
        }
        assert_eq!(cp, (10 + 2..10 + 93).collect::<Vec<_>>());
        let mut cp2 = (77..168).collect::<Vec<_>>();
        data.copy_from_slice(&mut cp2).unwrap();
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 93 - 2);
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u32::try_from(77 + i).unwrap(),
                    *x,
                    "d2: {} {}",
                    config_num,
                    i
                );
            }
        }

        // fill test
        let mut data =
            OpenCLDataHolder32::new(211133, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE)
                .unwrap();
        data.set_range(456..159937);
        data.fill(77851).unwrap();
        data.set_range_from(0..);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 211133);
            for (i, x) in rd.get()[0..456].iter().enumerate() {
                assert_eq!(0, *x, "d2: {} {}", config_num, i);
            }
            for (i, x) in rd.get()[456..159937].iter().enumerate() {
                assert_eq!(77851, *x, "d2: {} {}", config_num, i);
            }
            for (i, x) in rd.get()[159937..].iter().enumerate() {
                assert_eq!(0, *x, "d2: {} {}", config_num, i);
            }
        }
        // fill test
        let mut data =
            OpenCLDataHolder32::new(11133, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE)
                .unwrap();
        data.set_range(456..9937);
        data.fill(77269).unwrap();
        data.set_range_from(0..);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 11133);
            for (i, x) in rd.get()[0..456].iter().enumerate() {
                assert_eq!(0, *x, "d2: {} {}", config_num, i);
            }
            for (i, x) in rd.get()[456..9937].iter().enumerate() {
                assert_eq!(77269, *x, "d2: {} {}", config_num, i);
            }
            for (i, x) in rd.get()[9937..].iter().enumerate() {
                assert_eq!(0, *x, "d2: {} {}", config_num, i);
            }
        }
    }

    #[test]
    fn test_opencl_data_holder_64() {
        let config_num: usize = 0;
        let device = Device::new(*get_all_devices(CL_DEVICE_TYPE_GPU).unwrap().get(0).unwrap());
        let ctx = Arc::new(Context::from_device(&device).unwrap());
        let cmd_queue =
            unsafe { Arc::new(CommandQueue::create(&ctx, ctx.default_device(), 0).unwrap()) };
        let mut data =
            OpenCLDataHolder64::new(10, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE).unwrap();
        {
            let mut wr = data.get_mut().unwrap();
            for (i, x) in wr.get_mut().iter_mut().enumerate() {
                *x = u64::try_from(i * 111).unwrap();
            }
        }
        {
            let rd = data.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u64::try_from(i * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        {
            let mut out = vec![0u64; 10];
            unsafe {
                cmd_queue
                    .enqueue_read_buffer(data.buffer(), CL_BLOCKING, 0, &mut out, &[])
                    .unwrap();
            }
            for (i, x) in out.into_iter().enumerate() {
                assert_eq!(
                    u64::try_from(i * 111).unwrap(),
                    x,
                    "2: {} {}",
                    config_num,
                    i
                );
            }
        }
        data.set_range(2..8);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 6);
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u64::try_from((i + 2) * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        {
            let mut rd = data.get_mut().unwrap();
            assert_eq!(rd.get_mut().len(), 6);
            for (i, x) in rd.get_mut().iter().enumerate() {
                assert_eq!(
                    u64::try_from((i + 2) * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        data.set_range_from(3..);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 7);
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u64::try_from((i + 3) * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        {
            let mut rd = data.get_mut().unwrap();
            assert_eq!(rd.get_mut().len(), 7);
            for (i, x) in rd.get_mut().iter().enumerate() {
                assert_eq!(
                    u64::try_from((i + 3) * 111).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        data.set_range(7..2);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 0);
        }
        {
            let mut rd = data.get_mut().unwrap();
            assert_eq!(rd.get_mut().len(), 0);
        }

        // test new from slice
        let array = [3, 5, 2, 11, 581, 521];
        let mut data = OpenCLDataHolder64::new_from_slice(
            &array[..],
            ctx.clone(),
            cmd_queue.clone(),
            CL_MEM_READ_WRITE,
        )
        .unwrap();
        {
            let rd = data.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(array[i], *x, "1: {} {}", config_num, i);
            }
        }

        // test copy
        let data2 = data.copy().unwrap();
        {
            let rd = data2.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(array[i], *x, "1: {} {}", config_num, i);
            }
        }
        // test copy of range
        data.set_range(1..5);
        let data2 = data.copy().unwrap();
        {
            assert_eq!(data2.len(), 4);
            let rd = data2.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(array[i + 1], *x, "1: {} {}", config_num, i);
            }
        }

        // process tests
        let mut data =
            OpenCLDataHolder64::new(10, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE).unwrap();
        {
            let mut wr = data.get_mut().unwrap();
            for (i, x) in wr.get_mut().iter_mut().enumerate() {
                *x = u64::try_from(i * 337).unwrap();
            }
        }
        assert!(
            data.process(|d| {
                d.iter()
                    .enumerate()
                    .all(|(i, v)| *v == u64::try_from(i * 337).unwrap())
            })
            .unwrap()
        );
        // process_mut tests
        data.process_mut(|d| {
            for (i, v) in d.iter_mut().enumerate() {
                *v *= 7 * u64::try_from(i).unwrap();
            }
        })
        .unwrap();
        {
            let rd = data.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u64::try_from(7 * 337 * i * i).unwrap(),
                    *x,
                    "1: {} {}",
                    config_num,
                    i
                );
            }
        }
        data.set_range(1..7);
        assert!(
            data.process(|d| {
                d.iter()
                    .enumerate()
                    .all(|(i, v)| *v == u64::try_from((i + 1) * (i + 1) * 7 * 337).unwrap())
            })
            .unwrap()
        );
        data.set_range(2..8);
        data.process_mut(|d| {
            for (i, v) in d.iter_mut().enumerate() {
                *v += 5 * u64::try_from(i).unwrap()
            }
        })
        .unwrap();
        data.set_range_from(0..);
        {
            let rd = data.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                let mut exp = u64::try_from(7 * 337 * i * i).unwrap();
                if i >= 2 && i < 8 {
                    exp += 5 * u64::try_from(i - 2).unwrap()
                }
                assert_eq!(exp, *x, "1: {} {}", config_num, i);
            }
        }

        // copy from/to slice
        let mut data = OpenCLDataHolder64::new_from_slice(
            &(10..110).collect::<Vec<_>>(),
            ctx.clone(),
            cmd_queue.clone(),
            CL_MEM_READ_WRITE,
        )
        .unwrap();
        data.set_range(2..93);
        let mut cp = vec![0u64; 93 - 2];
        data.copy_to_slice(&mut cp).unwrap();
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 93 - 2);
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u64::try_from(10 + 2 + i).unwrap(),
                    *x,
                    "d1: {} {}",
                    config_num,
                    i
                );
            }
        }
        assert_eq!(cp, (10 + 2..10 + 93).collect::<Vec<_>>());
        let mut cp2 = (77..168).collect::<Vec<_>>();
        data.copy_from_slice(&mut cp2).unwrap();
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 93 - 2);
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(
                    u64::try_from(77 + i).unwrap(),
                    *x,
                    "d2: {} {}",
                    config_num,
                    i
                );
            }
        }

        // fill test
        let mut data =
            OpenCLDataHolder64::new(211133, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE)
                .unwrap();
        data.set_range(456..159937);
        data.fill(77851).unwrap();
        data.set_range_from(0..);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 211133);
            for (i, x) in rd.get()[0..456].iter().enumerate() {
                assert_eq!(0, *x, "d2: {} {}", config_num, i);
            }
            for (i, x) in rd.get()[456..159937].iter().enumerate() {
                assert_eq!(77851, *x, "d2: {} {}", config_num, i);
            }
            for (i, x) in rd.get()[159937..].iter().enumerate() {
                assert_eq!(0, *x, "d2: {} {}", config_num, i);
            }
        }
        // fill test
        let mut data =
            OpenCLDataHolder64::new(11133, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE)
                .unwrap();
        data.set_range(456..9937);
        data.fill(77269).unwrap();
        data.set_range_from(0..);
        {
            let rd = data.get().unwrap();
            assert_eq!(rd.get().len(), 11133);
            for (i, x) in rd.get()[0..456].iter().enumerate() {
                assert_eq!(0, *x, "d2: {} {}", config_num, i);
            }
            for (i, x) in rd.get()[456..9937].iter().enumerate() {
                assert_eq!(77269, *x, "d2: {} {}", config_num, i);
            }
            for (i, x) in rd.get()[9937..].iter().enumerate() {
                assert_eq!(0, *x, "d2: {} {}", config_num, i);
            }
        }
    }

    #[test]
    fn test_opencl_data_slices() {
        let device = Device::new(*get_all_devices(CL_DEVICE_TYPE_GPU).unwrap().get(0).unwrap());
        let ctx = Arc::new(Context::from_device(&device).unwrap());
        let cmd_queue =
            unsafe { Arc::new(CommandQueue::create(&ctx, ctx.default_device(), 0).unwrap()) };
        let mut data = OpenCLDataHolder32::new_from_slice(
            &(10..110).collect::<Vec<_>>(),
            ctx.clone(),
            cmd_queue.clone(),
            CL_MEM_READ_WRITE,
        )
        .unwrap();
        data.set_range(3..67);
        let slice1 = data.data_slice(33..78);
        {
            assert_eq!(3..67, data.range());
            let rd = data.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(u32::try_from(3 + i + 10).unwrap(), *x, "1: {}", i);
            }
        }
        {
            assert_eq!(33..78, slice1.range());
            let rd = slice1.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(u32::try_from(33 + i + 10).unwrap(), *x, "2: {}", i);
            }
        }
        let slice1 = data.data_slice_mut(25..84);
        {
            assert_eq!(25..84, slice1.range());
            let rd = slice1.get().unwrap();
            for (i, x) in rd.get().iter().enumerate() {
                assert_eq!(u32::try_from(25 + i + 10).unwrap(), *x, "3: {}", i);
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    struct MyElem([u32; 13]);

    #[test]
    fn test_opencl_data_holder_custom_fill() {
        let device = Device::new(*get_all_devices(CL_DEVICE_TYPE_GPU).unwrap().get(0).unwrap());
        let ctx = Arc::new(Context::from_device(&device).unwrap());
        let cmd_queue =
            unsafe { Arc::new(CommandQueue::create(&ctx, ctx.default_device(), 0).unwrap()) };
        for len in [334, 945, 4412, 1024, 1256, 3672, 148491] {
            let mut data = OpenCLDataHolder::<MyElem>::new(
                len,
                ctx.clone(),
                cmd_queue.clone(),
                CL_MEM_READ_WRITE,
            )
            .unwrap();
            {
                let rd = data.get().unwrap();
                for (i, x) in rd.get().iter().enumerate() {
                    assert_eq!(MyElem::default(), *x, "1: {}", i);
                }
            }
            let myvalue = MyElem([13, 12, 11, 7, 8, 9, 10, 6, 5, 4, 1, 2, 3]);
            data.fill(myvalue).unwrap();
            {
                let rd = data.get().unwrap();
                for (i, x) in rd.get().iter().enumerate() {
                    assert_eq!(myvalue, *x, "2: {} {}", len, i);
                }
            }
            let myvalue2 = MyElem([213, 12, 211, 557, 8, 19, 10, 6, 5, 4, 661, 112, 3]);
            data.set_range(200..len);
            data.fill(myvalue2).unwrap();
            data.set_range(0..len);
            {
                let rd = data.get().unwrap();
                for (i, x) in rd.get().iter().enumerate() {
                    if i >= 200 {
                        assert_eq!(myvalue2, *x, "3: {} {}", len, i);
                    } else {
                        assert_eq!(myvalue, *x, "3: {} {}", len, i);
                    }
                }
            }
        }
    }

    #[test]
    fn test_opencl_data_holder_empties() {
        let device = Device::new(*get_all_devices(CL_DEVICE_TYPE_GPU).unwrap().get(0).unwrap());
        let ctx = Arc::new(Context::from_device(&device).unwrap());
        let cmd_queue =
            unsafe { Arc::new(CommandQueue::create(&ctx, ctx.default_device(), 0).unwrap()) };
        let mut data =
            OpenCLDataHolder32::new(10, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE).unwrap();
        data.set_range(5..5);
        data.release().unwrap();
        let mut data =
            OpenCLDataHolder32::new(10, ctx.clone(), cmd_queue.clone(), CL_MEM_READ_WRITE).unwrap();
        data.set_range(5..5);
        let mut out = [];
        data.copy_to_slice(&mut out).unwrap();
        data.copy_from_slice(&out).unwrap();
        let datard = data.get().unwrap();
        assert_eq!(0, datard.get().len());
    }
}

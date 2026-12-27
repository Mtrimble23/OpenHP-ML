//! Tensor creation, views, copies and copy-on-write.

use openhp::{Error, MAX_DIMS, Tensor};

#[test]
fn construction_strides_and_indexing() {
    let mut t = Tensor::<f32>::zeros(&[2, 3, 4]).unwrap();
    assert_eq!((t.len(), t.ndim()), (24, 3));
    assert_eq!(t.strides(), [12, 4, 1]);
    assert!(t.is_contiguous());
    t[[1, 2, 3]] = 5.0;
    assert_eq!(t[[1, 2, 3]], 5.0);
    assert_eq!(t.get(&[1, 2, 3]), Some(5.0));
    assert_eq!(t.get(&[2, 0, 0]), None); 
    assert_eq!(t.get(&[0, 0]), None); 
    assert_eq!(t.as_slice().unwrap()[23], 5.0); 
}

#[test]
fn owned_memory_is_64_byte_aligned() {
    let t = Tensor::<f32>::zeros(&[3, 5]).unwrap();
    assert_eq!(t.as_slice().unwrap().as_ptr() as usize % 64, 0);
}

#[test]
fn transpose_is_a_view_and_contiguous_copies() {
    let t = Tensor::from_slice(&[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]).unwrap();
    let tt = t.transpose(0, 1).unwrap();
    assert_eq!(tt.shape(), [3, 2]);
    assert!(tt.shares_storage(&t) && !tt.is_contiguous());
    assert_eq!(tt[[2, 1]], 5.0);
    assert_eq!(tt.to_vec(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);

    let c = tt.contiguous();
    assert!(c.is_contiguous() && !c.shares_storage(&t));
    assert_eq!(c.to_vec(), tt.to_vec());
    assert!(t.contiguous().shares_storage(&t)); 

    assert_eq!(t.transpose(0, 2).unwrap_err(), Error::DimOutOfRange { dim: 2, ndim: 2 });
}

#[test]
fn reshape() {
    let t = Tensor::<f32>::zeros(&[2, 3, 4]).unwrap();
    let r = t.reshape(&[6, 4]).unwrap();
    assert!(r.shares_storage(&t));
    assert_eq!(r.strides(), [4, 1]);
    assert_eq!(t.reshape(&[5, 5]).unwrap_err(), Error::LengthMismatch { expected: 24, actual: 25 });
    let tt = t.transpose(0, 2).unwrap();
    assert_eq!(tt.reshape(&[24]).unwrap_err(), Error::NotContiguous { op: "reshape" });
}

#[test]
fn copy_on_write_keeps_tensors_independent() {
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let mut b = a.clone(); 
    assert!(b.shares_storage(&a));
    b[[0, 0]] = 100.0; 
    assert!(!b.shares_storage(&a));
    assert_eq!(a[[0, 0]], 1.0); 
    assert_eq!(b.to_vec(), [100.0, 2.0, 3.0, 4.0]);

    let before = b.as_slice().unwrap().as_ptr();
    b[[1, 1]] = 7.0;
    assert_eq!(b.as_slice().unwrap().as_ptr(), before);

    let mut at = a.transpose(0, 1).unwrap();
    at[[0, 1]] = -1.0;
    assert_eq!(a[[1, 0]], 3.0);
    assert_eq!(at.to_vec(), [1.0, -1.0, 2.0, 4.0]);
}

#[test]
fn from_static_borrows_without_copying() {
    static WEIGHTS: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let w = Tensor::from_static(&WEIGHTS, &[2, 3]).unwrap();
    assert!(w.is_static());
    assert_eq!(w.as_slice().unwrap().as_ptr(), WEIGHTS.as_ptr());
    assert_eq!(w[[1, 0]], 4.0);

    let mut w2 = w.clone();
    w2[[0, 0]] = 9.0;
    assert!(!w2.is_static() && WEIGHTS[0] == 1.0);

    assert_eq!(
        Tensor::from_static(&WEIGHTS, &[4, 2]).unwrap_err(),
        Error::LengthMismatch { expected: 8, actual: 6 }
    );
}

#[test]
fn edge_cases_and_errors() {
    let z = Tensor::<f64>::zeros(&[0, 3]).unwrap();
    assert!(z.is_empty() && z.to_vec().is_empty());
    let s = Tensor::<i32>::zeros(&[]).unwrap(); 
    assert_eq!((s.len(), s.ndim(), s[[]]), (1, 0, 0));

    let too_many = [1usize; MAX_DIMS + 1];
    assert_eq!(
        Tensor::<f32>::zeros(&too_many).unwrap_err(),
        Error::TooManyDims { ndim: MAX_DIMS + 1, max: MAX_DIMS }
    );
    assert_eq!(Tensor::<f32>::zeros(&[usize::MAX, 2]).unwrap_err(), Error::SizeOverflow);
    assert_eq!(
        Tensor::from_slice(&[1.0f32, 2.0], &[3]).unwrap_err(),
        Error::LengthMismatch { expected: 3, actual: 2 }
    );
    assert_eq!(Tensor::full(&[2], 1.5f64).unwrap().to_vec(), [1.5, 1.5]);
}

#[test]
#[should_panic(expected = "out of range")]
fn indexing_out_of_range_panics() {
    let t = Tensor::<f32>::zeros(&[2, 2]).unwrap();
    let _ = t[[2, 0]];
}

#[cfg(target_vendor = "apple")]
#[test]
fn big_buffers_are_page_aligned_on_apple() {
    // 256 KB and up start on a 16 KB page, so Metal can use them in place.
    let big = Tensor::<f32>::zeros(&[256, 256]).unwrap();
    assert_eq!(big.as_slice().unwrap().as_ptr() as usize % (16 * 1024), 0);
    let small = Tensor::<f32>::zeros(&[100, 100]).unwrap(); // 40 KB: stays 64-byte aligned
    assert_eq!(small.as_slice().unwrap().as_ptr() as usize % 64, 0);
}
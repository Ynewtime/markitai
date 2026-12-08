//! Fast RGB8 JPEG encoding: uses macOS ImageIO's hardware/SIMD encoder when
//! available and falls back cleanly to `image`'s pure-Rust `JpegEncoder`
//! everywhere else.

use image::ImageEncoder;
use std::io::Write;

/// Encodes packed 8-bit RGB pixels (`width * height * 3` bytes) as baseline
/// JPEG at `quality` (1..=100) into `out`.
pub(crate) fn encode_rgb<W: Write>(
    rgb: &[u8],
    width: u32,
    height: u32,
    quality: u8,
    out: &mut W,
) -> std::result::Result<(), image::ImageError> {
    let quality = quality.clamp(1, 100);
    #[cfg(target_os = "macos")]
    if let Some(encoded) = encode_rgb_macos(rgb, width, height, quality) {
        out.write_all(&encoded)
            .map_err(image::ImageError::IoError)?;
        return Ok(());
    }
    image::codecs::jpeg::JpegEncoder::new_with_quality(out, quality).write_image(
        rgb,
        width,
        height,
        image::ExtendedColorType::Rgb8,
    )
}

#[cfg(target_os = "macos")]
fn encode_rgb_macos(rgb: &[u8], width: u32, height: u32, quality: u8) -> Option<Vec<u8>> {
    use crate::system_frameworks::{self, Framework};
    use objc2_core_foundation::{CFDictionary, CFNumber, CFString};
    use std::ffi::c_void;
    use std::ptr;

    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(3)?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return None;
    }
    system_frameworks::open(Framework::ImageIO).ok()?;

    struct CfRef(*mut c_void);
    impl Drop for CfRef {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was created by a CoreFoundation/CoreGraphics/ImageIO
                // Create rule function and is released exactly once on drop.
                unsafe { CFRelease(self.0) };
            }
        }
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFDataCreateMutable(allocator: *const c_void, capacity: isize) -> *mut c_void;
        fn CFDataGetBytePtr(data: *const c_void) -> *const u8;
        fn CFDataGetLength(data: *const c_void) -> isize;
        fn CFRelease(cf: *const c_void);
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGColorSpaceCreateDeviceRGB() -> *mut c_void;
        fn CGDataProviderCreateWithData(
            info: *mut c_void,
            data: *const c_void,
            size: usize,
            release_data: Option<unsafe extern "C" fn(*mut c_void, *const c_void, usize)>,
        ) -> *mut c_void;
        fn CGImageCreate(
            width: usize,
            height: usize,
            bits_per_component: usize,
            bits_per_pixel: usize,
            bytes_per_row: usize,
            space: *const c_void,
            bitmap_info: u32,
            provider: *const c_void,
            decode: *const f64,
            should_interpolate: bool,
            intent: i32,
        ) -> *mut c_void;
    }

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        static kCGImageDestinationLossyCompressionQuality: &'static CFString;
        fn CGImageDestinationCreateWithData(
            data: *mut c_void,
            uti: *const c_void,
            count: usize,
            options: *const c_void,
        ) -> *mut c_void;
        fn CGImageDestinationAddImage(
            dest: *mut c_void,
            image: *const c_void,
            properties: *const c_void,
        );
        fn CGImageDestinationFinalize(dest: *mut c_void) -> bool;
    }

    let row_bytes = (width as usize).checked_mul(3)?;
    // SAFETY: `rgb` remains borrowed and immutable until `image` and `provider`
    // are dropped at the end of this function (before returning).
    let provider = CfRef(unsafe {
        CGDataProviderCreateWithData(ptr::null_mut(), rgb.as_ptr().cast(), rgb.len(), None)
    });
    if provider.0.is_null() {
        return None;
    }
    let space = CfRef(unsafe { CGColorSpaceCreateDeviceRGB() });
    if space.0.is_null() {
        return None;
    }
    let image = CfRef(unsafe {
        CGImageCreate(
            width as usize,
            height as usize,
            8,
            24,
            row_bytes,
            space.0,
            0, // kCGBitmapByteOrderDefault | kCGImageAlphaNone
            provider.0,
            ptr::null(),
            false,
            0, // kCGRenderingIntentDefault
        )
    });
    if image.0.is_null() {
        return None;
    }
    let mutable_data = CfRef(unsafe { CFDataCreateMutable(ptr::null(), 0) });
    if mutable_data.0.is_null() {
        return None;
    }
    let uti = CFString::from_static_str("public.jpeg");
    let dest = CfRef(unsafe {
        CGImageDestinationCreateWithData(
            mutable_data.0,
            (&*uti as *const CFString).cast(),
            1,
            ptr::null(),
        )
    });
    if dest.0.is_null() {
        return None;
    }
    let q = CFNumber::new_f64(f64::from(quality) / 100.0);
    let props = CFDictionary::<CFString, CFNumber>::from_slices(
        &[unsafe { kCGImageDestinationLossyCompressionQuality }],
        &[&*q],
    );
    let finalized = unsafe {
        CGImageDestinationAddImage(
            dest.0,
            image.0,
            (&*props as *const CFDictionary<CFString, CFNumber>).cast(),
        );
        CGImageDestinationFinalize(dest.0)
    };
    if !finalized {
        return None;
    }
    let len = unsafe { CFDataGetLength(mutable_data.0) };
    if len <= 0 {
        return None;
    }
    let ptr = unsafe { CFDataGetBytePtr(mutable_data.0) };
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `mutable_data` is live and non-empty with `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) }.to_vec();
    Some(bytes)
}

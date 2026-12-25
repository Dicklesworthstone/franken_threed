//! Owned field transactions for guarded Three.js r186 MarchingCubes ball loops.
//!
//! The host prepares colors, proves the closed source span and owns publication.
//! This module preserves the source's ball/plane order, f64 expressions and each
//! individual f32 store. It does not polygonize or change any geometry/cache state.

use alloc::vec::Vec;
use core::{fmt, ops::Range};

/// A malformed or bounded-out transaction; no partial result is returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MarchingCubesError {
    /// The grid size is outside the guarded source route's range of 1..=256.
    Size(u32),
    /// Ball records must contain eight doubles each, with at most 4096 balls.
    BallLength(usize),
    /// Plane records must contain three doubles each.
    PlaneLength(usize),
    /// A plane record has an axis other than 0 (X), 1 (Y) or 2 (Z).
    PlaneAxis(usize),
    /// A window base lies outside the source grid or an accessed cell is absent.
    Window(&'static str),
    /// A store would create a NaN whose payload bytes require source execution.
    NanStore(&'static str),
    /// The loop-entry limit is outside 1..=1_000_000_000.
    InvalidIterationLimit(u32),
    /// Evaluating the transaction would exceed its total source loop-entry limit.
    IterationLimit,
    /// The concatenated owned result could not be allocated.
    Allocation,
}

impl fmt::Display for MarchingCubesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Size(size) => write!(f, "MarchingCubes grid size {size} is outside 1..=256"),
            Self::BallLength(length) => write!(
                f,
                "MarchingCubes ball bank needs at most 4096 complete eight-double records, got {length} values"
            ),
            Self::PlaneLength(length) => write!(
                f,
                "MarchingCubes plane bank needs complete three-double records, got {length} values"
            ),
            Self::PlaneAxis(row) => write!(f, "MarchingCubes plane {row} has an invalid axis"),
            Self::Window(name) => write!(
                f,
                "MarchingCubes {name} window does not contain a source cell"
            ),
            Self::NanStore(name) => write!(
                f,
                "MarchingCubes {name} NaN store requires source execution"
            ),
            Self::InvalidIterationLimit(limit) => {
                write!(f, "invalid MarchingCubes iteration limit {limit}")
            }
            Self::IterationLimit => write!(f, "MarchingCubes iteration limit exceeded"),
            Self::Allocation => write!(f, "could not allocate MarchingCubes field result"),
        }
    }
}

impl core::error::Error for MarchingCubesError {}

fn enter_loop(remaining: &mut u32) -> Result<(), MarchingCubesError> {
    *remaining = remaining
        .checked_sub(1)
        .ok_or(MarchingCubesError::IterationLimit)?;
    Ok(())
}

fn ball_bounds(center: f64, radius: f64, size: usize) -> Range<usize> {
    let mut start = (center - radius).floor();
    if start < 1.0 {
        start = 1.0;
    }
    let mut end = (center + radius).floor();
    if end > (size - 1) as f64 {
        end = (size - 1) as f64;
    }
    // A true comparison proves both bounds finite, integral and within the
    // grid. NaN bounds retain the source's empty-loop behavior, not a cast to 0.
    if start < end {
        start as usize..end as usize
    } else {
        0..0
    }
}

fn add_to_window(
    values: &mut [f32],
    base: usize,
    index: usize,
    value: f64,
    name: &'static str,
) -> Result<(), MarchingCubesError> {
    let relative = index
        .checked_sub(base)
        .ok_or(MarchingCubesError::Window(name))?;
    let cell = values
        .get_mut(relative)
        .ok_or(MarchingCubesError::Window(name))?;
    let sum = f64::from(*cell) + value;
    // A typed alias can observe NaN payload bytes. Keep the entire transaction
    // in source when arithmetic would produce a NaN; untouched payloads remain
    // exact copies. Earlier changes are still private and are discarded.
    if sum.is_nan() {
        return Err(MarchingCubesError::NanStore(name));
    }
    *cell = sum as f32;
    Ok(())
}

/// Evaluates ordered ball additions followed by ordered plane additions.
///
/// Each ball record is `[x, y, z, strength, subtract, r, g, b]`; each plane is
/// `[axis, strength, subtract]`, with axes 0/1/2 denoting X/Y/Z. Coordinates and
/// colors are source values, not normalized or prematurely narrowed. Exceptional
/// values follow the source comparisons and arithmetic, including empty NaN
/// bounds, infinite radii and signed zero. Any store producing NaN is declined
/// so the host can preserve the original engine's observable NaN payload bytes.
///
/// `field_base` and `palette_base` are element offsets into the full source grid.
/// The owned arrays can be smaller windows or contain extra trailing elements.
/// Every actual source access is checked relative to its window. Unwritten
/// values, including signed zeros and NaN payloads, are retained bit for bit.
///
/// The result concatenates the updated field and palette, using their original
/// lengths. The source-shaped shared fuel counter charges every entered ball,
/// plane, axis, row and cell loop. All arithmetic and output allocation is private;
/// callers publish the complete result only after success. No callbacks occur.
///
/// # Errors
/// Rejects malformed grid/record/limit inputs, unavailable window cells, NaN
/// stores, loop budget exhaustion and allocation failure without a partial result.
#[allow(clippy::too_many_arguments)]
pub fn marching_cubes_field(
    field: Vec<f32>,
    palette: Vec<f32>,
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field_base: u32,
    palette_base: u32,
    max_iterations: u32,
) -> Result<Vec<f32>, MarchingCubesError> {
    let (mut field, mut palette) = marching_cubes_field_windows(
        field,
        palette,
        size,
        balls,
        planes,
        field_base,
        palette_base,
        max_iterations,
    )?;
    field
        .try_reserve_exact(palette.len())
        .map_err(|_| MarchingCubesError::Allocation)?;
    field.append(&mut palette);
    Ok(field)
}

/// Apply the same additions as [`marching_cubes_field`] in the two owned input
/// allocations. Callers that can publish both windows together need no joined
/// allocation. Neither window is returned on failure.
///
/// # Errors
/// As for [`marching_cubes_field`], except that no output allocation is needed.
#[allow(clippy::too_many_arguments)]
pub fn marching_cubes_field_windows(
    mut field: Vec<f32>,
    mut palette: Vec<f32>,
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field_base: u32,
    palette_base: u32,
    max_iterations: u32,
) -> Result<(Vec<f32>, Vec<f32>), MarchingCubesError> {
    fill_windows(
        &mut field,
        &mut palette,
        size,
        balls,
        planes,
        field_base,
        palette_base,
        max_iterations,
    )?;
    Ok((field, palette))
}

/// Fill the checked public windows in the private grid consumed by an adjacent
/// polygonizer. Without vertex colors only the palette window is needed.
///
/// # Errors
/// Rejects grids outside 1..=128, invalid windows and any failed addition.
pub fn marching_cubes_cleared_grid(
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field: Range<usize>,
    palette: Range<usize>,
    colors: bool,
    max_iterations: u32,
) -> Result<(Vec<f32>, Vec<f32>), MarchingCubesError> {
    if !(1..=128).contains(&size) {
        return Err(MarchingCubesError::Size(size));
    }
    let points = (size as usize).pow(3);
    if field.start > field.end || field.end > points {
        return Err(MarchingCubesError::Window("field"));
    }
    if palette.start > palette.end || palette.end > 3 * points {
        return Err(MarchingCubesError::Window("palette"));
    }
    let mut rgb = vec![0.0; if colors { 3 * points } else { palette.len() }];
    let mut samples = vec![0.0; points];
    let start = if colors { palette.start } else { 0 };
    fill_windows(
        &mut samples[field.clone()],
        &mut rgb[start..start + palette.len()],
        size,
        balls,
        planes,
        field.start as u32,
        palette.start as u32,
        max_iterations,
    )?;
    Ok((samples, rgb))
}

#[allow(clippy::too_many_arguments)]
fn fill_windows(
    field: &mut [f32],
    palette: &mut [f32],
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field_base: u32,
    palette_base: u32,
    max_iterations: u32,
) -> Result<(), MarchingCubesError> {
    if !(1..=256).contains(&size) {
        return Err(MarchingCubesError::Size(size));
    }
    if balls.len() % 8 != 0 || balls.len() / 8 > 4096 {
        return Err(MarchingCubesError::BallLength(balls.len()));
    }
    if planes.len() % 3 != 0 {
        return Err(MarchingCubesError::PlaneLength(planes.len()));
    }
    for (row, plane) in planes.chunks_exact(3).enumerate() {
        if plane[0] != 0.0 && plane[0] != 1.0 && plane[0] != 2.0 {
            return Err(MarchingCubesError::PlaneAxis(row));
        }
    }
    if !(1..=1_000_000_000).contains(&max_iterations) {
        return Err(MarchingCubesError::InvalidIterationLimit(max_iterations));
    }
    let size = size as usize;
    let size2 = size * size;
    let size3 = size2 * size;
    let field_base = field_base as usize;
    let palette_base = palette_base as usize;
    if field_base > size3 {
        return Err(MarchingCubesError::Window("field"));
    }
    if palette_base > size3 * 3 {
        return Err(MarchingCubesError::Window("palette"));
    }
    let mut remaining = max_iterations;
    let size_number = size as f64;

    for ball in balls.chunks_exact(8) {
        enter_loop(&mut remaining)?;
        let [ballx, bally, ballz, strength, subtract, red, green, blue] = [
            ball[0], ball[1], ball[2], ball[3], ball[4], ball[5], ball[6], ball[7],
        ];
        // Math.sign preserves both zero signs and NaN, unlike f64::signum.
        let sign = if strength == 0.0 || strength.is_nan() {
            strength
        } else if strength < 0.0 {
            -1.0
        } else {
            1.0
        };
        let strength = strength.abs();
        let radius = size_number * (strength / subtract).sqrt();
        let zs = ballz * size_number;
        let ys = bally * size_number;
        let xs = ballx * size_number;
        let z_bounds = ball_bounds(zs, radius, size);
        let y_bounds = ball_bounds(ys, radius, size);
        let x_bounds = ball_bounds(xs, radius, size);

        for z in z_bounds {
            enter_loop(&mut remaining)?;
            let z_offset = size2 * z;
            let fz = z as f64 / size_number - ballz;
            let fz2 = fz * fz;
            for y in y_bounds.clone() {
                enter_loop(&mut remaining)?;
                let y_offset = z_offset + size * y;
                let fy = y as f64 / size_number - bally;
                let fy2 = fy * fy;
                for x in x_bounds.clone() {
                    enter_loop(&mut remaining)?;
                    let fx = x as f64 / size_number - ballx;
                    let val = strength / (0.000001 + fx * fx + fy2 + fz2) - subtract;
                    if val > 0.0 {
                        let index = y_offset + x;
                        add_to_window(field, field_base, index, val * sign, "field")?;
                        let dx = x as f64 - xs;
                        let dy = y as f64 - ys;
                        let dz = z as f64 - zs;
                        let ratio = (dx * dx + dy * dy + dz * dz).sqrt() / radius;
                        let contrib =
                            1.0 - ratio * ratio * ratio * (ratio * (ratio * 6.0 - 15.0) + 10.0);
                        add_to_window(palette, palette_base, index * 3, red * contrib, "palette")?;
                        add_to_window(
                            palette,
                            palette_base,
                            index * 3 + 1,
                            green * contrib,
                            "palette",
                        )?;
                        add_to_window(
                            palette,
                            palette_base,
                            index * 3 + 2,
                            blue * contrib,
                            "palette",
                        )?;
                    }
                }
            }
        }
    }

    for plane in planes.chunks_exact(3) {
        enter_loop(&mut remaining)?;
        let [axis, strength, subtract] = [plane[0], plane[1], plane[2]];
        let mut dist = size_number * (strength / subtract).sqrt();
        if dist > size_number {
            dist = size_number;
        }
        let mut coordinate = 0;
        while (coordinate as f64) < dist {
            enter_loop(&mut remaining)?;
            let divided = coordinate as f64 / size_number;
            let squared = divided * divided;
            let val = strength / (0.0001 + squared) - subtract;
            if val > 0.0 {
                for row in 0..size {
                    enter_loop(&mut remaining)?;
                    for column in 0..size {
                        enter_loop(&mut remaining)?;
                        // X is x/y/z, Y is y/x/z, and Z is z/y/x, exactly as
                        // in the pinned methods. Grid indices are exact integers.
                        let index = if axis == 0.0 {
                            size2 * column + (coordinate + row * size)
                        } else if axis == 1.0 {
                            size2 * column + (coordinate * size + row)
                        } else {
                            (size2 * coordinate + row * size) + column
                        };
                        add_to_window(field, field_base, index, val, "field")?;
                    }
                }
            }
            coordinate += 1;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn run(size: u32, balls: &[f64], planes: &[f64]) -> Vec<f32> {
        let count = (size * size * size) as usize;
        marching_cubes_field(
            vec![0.0; count],
            vec![0.0; count * 3],
            size,
            balls,
            planes,
            0,
            0,
            1_000_000,
        )
        .unwrap()
    }

    #[test]
    fn adjacent_update_owns_the_grid_but_only_writes_admitted_windows() {
        let balls = [0.5, 0.5, 0.5, 0.8, 8.0, 0.2, 0.4, 0.6];
        let full = run(8, &balls, &[]);
        for colors in [false, true] {
            let (field, rgb) =
                marching_cubes_cleared_grid(8, &balls, &[], 64..448, 192..1344, colors, 1_000_000)
                    .unwrap();
            assert_eq!(field, full[..512]);
            let palette = &full[512..];
            assert_eq!(rgb, if colors { palette } else { &palette[192..1344] });
            assert_eq!(
                marching_cubes_cleared_grid(8, &balls, &[], 0..3, 0..1536, colors, 1_000_000),
                Err(MarchingCubesError::Window("field"))
            );
            assert_eq!(
                marching_cubes_cleared_grid(8, &balls, &[], 0..512, 0..4, colors, 1_000_000),
                Err(MarchingCubesError::Window("palette"))
            );
        }
    }

    #[test]
    fn private_windows_reuse_both_allocations_and_preserve_unwritten_bits() {
        let balls = [0.5, 0.5, 0.5, 0.8, 8.0, 0.2, 0.4, 0.6];
        let planes = [1.0, 2.0, 12.0];
        let mut field = vec![0.0; 512];
        let mut palette = vec![0.0; 1344];
        field[511] = -0.0;
        palette[0] = f32::from_bits(0x7fc0_1234);
        let original = (field.as_ptr(), palette.as_ptr());
        let (field, palette) =
            marching_cubes_field_windows(field, palette, 8, &balls, &planes, 0, 192, 1_000_000)
                .unwrap();
        assert_eq!((field.as_ptr(), palette.as_ptr()), original);
        assert_eq!(field[511].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(palette[0].to_bits(), 0x7fc0_1234);
        assert_eq!(field[0], (2.0 / 0.0001 - 12.0) as f32);
        let center = 3 * (4 * 64 + 4 * 8 + 4) - 192;
        assert_eq!(&palette[center..center + 3], &[0.2, 0.4, 0.6]);
    }

    #[test]
    fn preserves_each_ball_store_and_the_source_color_polynomial() {
        let balls = [0.5, 0.5, 0.5, 0.8, 8.0, 0.2, 0.4, 0.6];
        let output = run(8, &balls, &[]);
        let center = 4 * 64 + 4 * 8 + 4;
        assert_eq!(output[center], (0.8 / 0.000001 - 8.0) as f32);
        assert_eq!(
            &output[512 + center * 3..512 + center * 3 + 3],
            &[0.2, 0.4, 0.6]
        );
        let ratio = 1.0 / (8.0_f64 * (0.8_f64 / 8.0).sqrt());
        let contrib = 1.0 - ratio * ratio * ratio * (ratio * (ratio * 6.0 - 15.0) + 10.0);
        assert_eq!(output[512 + (center + 1) * 3], (0.2 * contrib) as f32);
        assert_eq!(output[0], 0.0);
        assert_eq!(output[511], 0.0);

        let mut repeated = balls.to_vec();
        repeated.extend_from_slice(&balls);
        repeated[11] = -0.8;
        let repeated = run(8, &repeated, &[]);
        let val = 0.8 / 0.000001 - 8.0;
        assert_eq!(repeated[center], (f64::from(val as f32) - val) as f32);
    }

    #[test]
    fn ordered_planes_keep_signed_strength_and_do_not_touch_palette() {
        let output = run(3, &[], &[0.0, 0.2, 2.0, 1.0, 0.4, 4.0, 2.0, 0.3, 3.0]);
        let x = (0.2 / 0.0001 - 2.0) as f32;
        let xy = (f64::from(x) + (0.4 / 0.0001 - 4.0)) as f32;
        assert_eq!(output[0], (f64::from(xy) + (0.3 / 0.0001 - 3.0)) as f32);
        assert_eq!(output[13], 0.0);
        assert!(output[27..].iter().all(|&value| value == 0.0));
        let negative = run(3, &[], &[0.0, -0.2, -2.0]);
        assert!(negative.iter().all(|&value| value == 0.0));
    }

    #[test]
    fn rebased_windows_keep_unwritten_bits_and_trailing_values() {
        let size = 8;
        let count = 512;
        let balls = [0.5, 0.5, 0.5, 0.8, 8.0, 0.2, 0.4, 0.6];
        let field_base = 64;
        let palette_base = 192;
        let mut field = vec![0.0; count - field_base + 2];
        let mut palette = vec![0.0; count * 3 - palette_base + 2];
        field[0] = -0.0;
        field[count - field_base] = f32::from_bits(0x7fc0_1234);
        field[count - field_base + 1] = 7.0;
        palette[count * 3 - palette_base] = f32::from_bits(0xffc0_5678);
        palette[count * 3 - palette_base + 1] = -0.0;
        let split = field.len();
        let output = marching_cubes_field(
            field,
            palette,
            size,
            &balls,
            &[],
            field_base as u32,
            palette_base as u32,
            1_000_000,
        )
        .unwrap();
        let reference = run(size, &balls, &[]);
        assert_eq!(output[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(
            &output[1..count - field_base],
            &reference[field_base + 1..count]
        );
        assert_eq!(
            &output[split..split + count * 3 - palette_base],
            &reference[count + palette_base..]
        );
        assert_eq!(output[split - 2].to_bits(), 0x7fc0_1234);
        assert_eq!(output[split - 1], 7.0);
        assert_eq!(output[output.len() - 2].to_bits(), 0xffc0_5678);
        assert_eq!(output[output.len() - 1].to_bits(), (-0.0_f32).to_bits());
    }

    #[test]
    fn exceptional_bounds_preserve_empty_loops_and_infinite_contributions() {
        let no_op = [f64::NAN, 0.5, 0.5, 1.0, 8.0, 1.0, 1.0, 1.0];
        assert!(run(8, &no_op, &[]).iter().all(|&value| value == 0.0));
        let infinite = [0.5, 0.5, 0.5, f64::NEG_INFINITY, 8.0, 0.2, 0.4, 0.6];
        let output = run(8, &infinite, &[]);
        assert_eq!(output[4 * 64 + 4 * 8 + 4], f32::NEG_INFINITY);
        assert_eq!(output[512 + (4 * 64 + 4 * 8 + 4) * 3], 0.2);
        for strength in [0.0, -0.0, f64::NAN] {
            let ball = [0.5, 0.5, 0.5, strength, 8.0, 1.0, 1.0, 1.0];
            assert!(run(8, &ball, &[]).iter().all(|&value| value == 0.0));
        }
        let planes = [0.0, f64::NAN, 1.0, 1.0, 1.0, f64::NAN, 2.0, -1.0, 1.0];
        assert!(run(8, &[], &planes).iter().all(|&value| value == 0.0));
    }

    #[test]
    fn nan_stores_decline_the_whole_owned_result() {
        let mut ball = [0.5, 0.5, 0.5, 0.8, 8.0, 0.2, 0.4, 0.6];
        let center = 4 * 64 + 4 * 8 + 4;
        let mut field = vec![0.0; 512];
        field[center] = f32::from_bits(0x7fc0_1234);
        assert_eq!(
            marching_cubes_field(field, vec![0.0; 1536], 8, &ball, &[], 0, 0, 1000),
            Err(MarchingCubesError::NanStore("field"))
        );
        let mut palette = vec![0.0; 1536];
        palette[center * 3] = f32::from_bits(0xffc0_5678);
        assert_eq!(
            marching_cubes_field(vec![0.0; 512], palette, 8, &ball, &[], 0, 0, 1000),
            Err(MarchingCubesError::NanStore("palette"))
        );
        ball[5] = f64::NAN;
        assert_eq!(
            marching_cubes_field(vec![0.0; 512], vec![0.0; 1536], 8, &ball, &[], 0, 0, 1000),
            Err(MarchingCubesError::NanStore("palette"))
        );
        ball[5] = 0.2;
        ball[3] = f64::INFINITY;
        let mut field = vec![0.0; 512];
        field[center] = f32::NEG_INFINITY;
        assert_eq!(
            marching_cubes_field(field, vec![0.0; 1536], 8, &ball, &[], 0, 0, 1000),
            Err(MarchingCubesError::NanStore("field"))
        );
    }

    #[test]
    fn fuel_counts_outer_loops_even_when_inner_bounds_are_empty() {
        let ball = [f64::NAN, 0.5, 0.5, 0.8, 8.0, 1.0, 1.0, 1.0];
        // At size 4 there are two z entries, each with two y entries. X is
        // empty, but the ball + z + y source loops still need seven credits.
        assert_eq!(
            marching_cubes_field(vec![0.0; 64], vec![], 4, &ball, &[], 0, 0, 6),
            Err(MarchingCubesError::IterationLimit)
        );
        assert!(marching_cubes_field(vec![0.0; 64], vec![], 4, &ball, &[], 0, 0, 7).is_ok());
        // One plane, one active x slab, three y rows and nine z stores.
        assert_eq!(
            marching_cubes_field(vec![0.0; 27], vec![], 3, &[], &[0.0, 0.2, 2.0], 0, 0, 13),
            Err(MarchingCubesError::IterationLimit)
        );
        assert!(
            marching_cubes_field(vec![0.0; 27], vec![], 3, &[], &[0.0, 0.2, 2.0], 0, 0, 14).is_ok()
        );
    }

    #[test]
    fn validates_records_limits_and_late_window_accesses() {
        let call = |size, balls: &[f64], planes: &[f64], limit| {
            marching_cubes_field(vec![], vec![], size, balls, planes, 0, 0, limit)
        };
        assert_eq!(call(0, &[], &[], 1), Err(MarchingCubesError::Size(0)));
        assert_eq!(call(257, &[], &[], 1), Err(MarchingCubesError::Size(257)));
        assert_eq!(
            call(8, &[0.0; 7], &[], 1),
            Err(MarchingCubesError::BallLength(7))
        );
        assert_eq!(
            call(8, &[], &[0.0; 2], 1),
            Err(MarchingCubesError::PlaneLength(2))
        );
        assert_eq!(
            call(8, &[], &[f64::NAN, 1.0, 1.0], 1),
            Err(MarchingCubesError::PlaneAxis(0))
        );
        assert_eq!(
            call(8, &[], &[], 0),
            Err(MarchingCubesError::InvalidIterationLimit(0))
        );
        assert_eq!(
            call(8, &[], &[], 1_000_000_001),
            Err(MarchingCubesError::InvalidIterationLimit(1_000_000_001))
        );
        let ball = [0.5, 0.5, 0.5, 0.8, 8.0, 1.0, 1.0, 1.0];
        assert_eq!(
            call(8, &ball, &[], 1000),
            Err(MarchingCubesError::Window("field"))
        );
        assert_eq!(
            marching_cubes_field(vec![0.0; 512], vec![], 8, &ball, &[], 0, 0, 1000),
            Err(MarchingCubesError::Window("palette"))
        );
        assert_eq!(
            marching_cubes_field(vec![], vec![], 8, &[], &[], 513, 0, 1),
            Err(MarchingCubesError::Window("field"))
        );
    }
}

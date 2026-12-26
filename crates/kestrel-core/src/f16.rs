//! `f16` storage conversion (§8.3 `gdn_state=f16`): the committed GDN
//! state's storage format when the flag arms it — compute accumulates
//! f32, the store rounds through these halves. Same conversion the
//! `.q4m4` scale planes use (re-exported by `kestrel-convert`).

/// f32 → f16 bits (round-to-nearest-even, flushes subnormals toward zero
/// beyond the smallest normal — scales in this crate are normal-range).
#[must_use]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = i32::try_from((bits >> 23) & 0xff).unwrap_or(0) - 112;
    let mant = bits & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00; // inf/nan magnitude
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        // Subnormal: shift mantissa with implicit bit.
        let m = mant | 0x80_0000;
        let shift = 14 - exp;
        let half = (m >> shift) & 0x3ff;
        let round = (m >> (shift - 1)) & 1;
        return sign | ((half + round) as u16).min(0x3ff);
    }
    let half = ((exp as u32) << 10) | (mant >> 13);
    let round = (mant >> 12) & 1;
    (sign | ((half + round) as u16).min(0x7bff)) & 0x7fff | sign
}

/// f16 bits → f32 (exact).
#[must_use]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = u32::from(h & 0x3ff);
    let bits = match exp {
        0 => {
            if mant == 0 {
                sign
            } else {
                // Subnormal: normalize. value = mant·2^-24; after k
                // shifts the mantissa sits in [2^10, 2^11), so the f32
                // exponent field is 113 + e = 127 - 14 + e (the value
                // is 1.f·2^(-14-k)).
                let mut e = 0i32;
                let mut m = mant;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                sign | (((127 - 14 + e) as u32) << 23) | (m << 13)
            }
        }
        31 => sign | (0xff << 23) | (mant << 13),
        _ => sign | ((u32::from(exp + 112)) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::{f16_to_f32, f32_to_f16};

    #[test]
    fn round_trip_is_idempotent_on_the_grid() {
        // f16 normals over the state's magnitude range: decoding is
        // exact and re-encoding the decoded value is a no-op; the
        // rounding error stays within the 11-bit-mantissa bound
        // (≤ 2^-11 relative).
        for i in 0..600u32 {
            let x = (i as f32) * 0.375 - 100.0;
            let h = f32_to_f16(x);
            let y = f16_to_f32(h);
            assert_eq!(f32_to_f16(y), h, "idempotent at {x}");
            assert!(
                (y - x).abs() <= 5e-4 * x.abs().max(1e-4),
                "rounding bound at {x}: {y}"
            );
        }
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f32_to_f16(0.0), 0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        // §8.3 regression: the subnormal decode's exponent — the
        // smallest f16 subnormal is 2^-24 (one unit), and the GDN
        // state's decayed elements land in this range.
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
        assert_eq!(f32_to_f16(2.0_f32.powi(-24)), 0x0001);
        let v = -68.0_f32 * 2.0_f32.powi(-24); // 68 subnormal units, on the grid
        assert_eq!(f16_to_f32(f32_to_f16(v)), v);
        // A boundary value (67.5 units) rounds to nearest-even and
        // lands within half a subnormal unit.
        let b = -67.5_f32 * 2.0_f32.powi(-24); // the 67/68 round-to-even boundary
        assert!(
            (f16_to_f32(f32_to_f16(b)) - b).abs() <= 0.5 * 2.0_f32.powi(-24),
            "boundary subnormal rounds within half a unit"
        );
        for i in 1..1024u32 {
            let h = u16::try_from(i).unwrap_or(0);
            let x = f16_to_f32(h);
            assert_eq!(
                x,
                f32::from(u16::try_from(i).unwrap_or(0)) * 2.0_f32.powi(-24),
                "subnormal unit {i}"
            );
            assert_eq!(f32_to_f16(x), h, "subnormal re-encode {i}");
        }
    }
}

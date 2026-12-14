use crate::Sampler;

pub fn solve(
    sampler: Sampler,
    noise: &[f32],
    steps: usize,
    shift: f32,
    mut predict: impl FnMut(&[f32], f32, &mut [f32]),
) -> Vec<f32> {
    let time = |i: usize| {
        let u = (steps - i) as f64 / steps as f64;
        f64::from(shift) * u / (1. + (f64::from(shift) - 1.) * u)
    };
    let mut x = noise.to_vec();
    if sampler == Sampler::Euler {
        let mut velocity = vec![0.; x.len()];
        for i in 0..steps {
            let t = time(i);
            predict(&x, t as f32, &mut velocity);
            let dt = (t - time(i + 1)) as f32;
            for (x, v) in x.iter_mut().zip(&velocity) {
                *x -= dt * v;
            }
        }
        return x;
    }
    // Midpoint startup followed by variable-step Adams–Bashforth.
    let mut v = [vec![0.; x.len()], vec![0.; x.len()], vec![0.; x.len()]];
    let mut mid = vec![0.; x.len()];
    for i in 0..steps {
        let (t, end) = (time(i), time(i + 1));
        let dt = (t - end) as f32;
        predict(&x, t as f32, &mut v[i % 3]);
        if i == 0 {
            for ((m, x), a) in mid.iter_mut().zip(&x).zip(&v[0]) {
                *m = x - 0.5 * dt * a;
            }
            predict(&mid, ((t + end) * 0.5) as f32, &mut v[1]);
            for (x, a) in x.iter_mut().zip(&v[1]) {
                *x -= dt * a;
            }
        } else {
            let n = (i + 1).min(3);
            // Two-point Gauss quadrature exactly integrates a quadratic interpolant.
            let nodes = [t, time(i - 1), time(i.saturating_sub(2))];
            let mut w = [0.; 3];
            for (j, weight) in w[..n].iter_mut().enumerate() {
                let mut integral = 0.;
                for sign in [-1., 1.] {
                    let p = (t + end + sign * (t - end) / 3f64.sqrt()) * 0.5;
                    integral += (0..n)
                        .filter(|&k| k != j)
                        .map(|k| (p - nodes[k]) / (nodes[j] - nodes[k]))
                        .product::<f64>()
                        * 0.5;
                }
                *weight = integral as f32;
            }
            let [a, b, c] = [&v[i % 3], &v[(i + 2) % 3], &v[(i + 1) % 3]];
            for k in 0..x.len() {
                x[k] -= dt * (w[0] * a[k] + w[1] * b[k] + w[2] * c[k]);
            }
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_has_one_evaluation_per_step() {
        let mut times = Vec::new();
        let x = solve(Sampler::Euler, &[1.], 2, 1., |_, t, v| {
            times.push(t);
            v.fill(t);
        });
        assert_eq!(times, [1., 0.5]);
        assert_eq!(x, [0.25]);
    }
    #[test]
    fn integrates_linear_velocity_on_shifted_grid() {
        for shift in [0.7, 1., 2.5] {
            let mut nfe = 0;
            let x = solve(Sampler::Ab3, &[1., 2.], 15, shift, |_, t, out| {
                nfe += 1;
                out.fill(2. * t + 1.);
            });
            assert_eq!(nfe, 16);
            assert!((x[0] + 1.).abs() < 1e-5 && x[1].abs() < 1e-5);
        }
    }
}

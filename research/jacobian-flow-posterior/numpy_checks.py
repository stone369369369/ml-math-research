"""Independent NumPy change-of-variables and finite-difference checks."""
import numpy as np


def forward(z, a=0.3, b=0.5):
    u, v = np.asarray(z)
    s = a * np.tanh(u)
    return np.array([u, v * np.exp(s) + b * u**2])


def inverse(y, a=0.3, b=0.5):
    u, w = np.asarray(y)
    return np.array([u, (w - b * u**2) * np.exp(-a * np.tanh(u))])


def jacobian(z, a=0.3, b=0.5):
    u, v = np.asarray(z)
    s = a * np.tanh(u)
    return np.array([[1., 0.],
                     [v * np.exp(s) * a * (1 - np.tanh(u)**2) + 2*b*u, np.exp(s)]])


def fd_jacobian(f, z, h=1e-5):
    return np.column_stack([(f(z + h*e) - f(z - h*e))/(2*h)
                            for e in np.eye(len(z))])


def log_standard_normal(z):
    return -.5*(np.dot(z, z) + len(z)*np.log(2*np.pi))


def run():
    rng = np.random.default_rng(2026)
    errors = []
    for z in rng.normal(size=(100, 2)):
        y = forward(z)
        analytic = jacobian(z)
        fd = fd_jacobian(forward, z)
        errors.append([np.max(np.abs(inverse(y)-z)), np.max(np.abs(analytic-fd)),
                       abs(np.linalg.slogdet(analytic)[1] - .3*np.tanh(z[0]))])
    z = np.array([1., 2.])
    y = forward(z)
    logdet = np.linalg.slogdet(jacobian(z))[1]
    logq = log_standard_normal(z)-logdet
    out = dict(max_inverse_error=float(np.max(errors,axis=0)[0]),
               max_fd_jacobian_error=float(np.max(errors,axis=0)[1]),
               max_logdet_error=float(np.max(errors,axis=0)[2]),
               example_z=z.tolist(), example_y=y.tolist(), example_logdet=float(logdet),
               example_log_density=float(logq))
    assert max(out["max_inverse_error"],out["max_logdet_error"]) < 1e-12
    assert out["max_fd_jacobian_error"] < 1e-8
    return out


if __name__ == '__main__':
    import json
    print(json.dumps(run(), indent=2))

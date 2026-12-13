"""Energy-based elastic nuclear recoil rates with relativistic kinematics.

Based on the CRDM scattering formalism of Bringmann & Pospelov (2019),
arXiv:1810.10543, equations (1), (2), (13) and (14).
"""

import numpy as np
import numericalunits as nu

from scipy.integrate import quad

from wimprates.elastic_nr import (
    mn,
    reduced_mass,
    helm_form_factor_squared,
    ATOMIC_WEIGHT
)


def e_max_energy(T_chi, mw, m_nucleus):
    """Maximum nuclear recoil energy for relativistic elastic scattering.

    :param T_chi: Incoming DM kinetic energy
    :param mw: DM mass
    :param m_nucleus: Target nucleus mass

    All dimensional quantities follow numericalunits conventions.
    """

    # Convert particle masses into rest energies.
    M_chi = mw * nu.c0**2
    M_N = m_nucleus * nu.c0**2

    # Maximum relativistic energy transfer.
    return T_chi * (T_chi + 2 * M_chi) / (
        T_chi + (M_chi + M_N)**2 / (2 * M_N)
    )


def tmin_elastic(erec, mw, material='Xe'):
    """Minimum DM kinetic energy required to produce a nuclear recoil.

    :param erec: Nuclear recoil energy
    :param mw: DM mass
    :param material: Detector target material
    """

    if erec < 0:
        raise ValueError("Recoil energy cannot be negative.")

    # Rest energies of the DM particle and target nucleus.
    M_chi = mw * nu.c0**2
    M_N = mn(material) * nu.c0**2

    # Invert e_max_energy() to obtain a quadratic equation
    # in the incoming DM kinetic energy:
    # T_chi**2 + B*T_chi - C = 0.
    B = 2 * M_chi - erec
    C = erec * (M_chi + M_N)**2 / (2 * M_N)

    D = np.sqrt(B**2 + 4 * C)

    # Use an equivalent form of the positive quadratic root
    # to avoid numerical precision loss when D is close to B.
    if B >= 0:
        return 2 * C / (D + B)

    return (D - B) / 2


def rate_elastic_energy(
    erec, mw, sigma_nucleon, energy_flux,
    T_max, material='Xe', **kwargs
):
    """Differential elastic nuclear recoil rate per unit detector mass.

    Assumes spin-independent, isospin-conserving elastic scattering,
    with an energy-independent reference cross section and isotropic
    CM scattering before applying the nuclear form factor.

    :param erec: Nuclear recoil energy (positive scalar)
    :param mw: DM mass
    :param sigma_nucleon: Zero-momentum DM-nucleon cross section
    :param energy_flux: Callable returning differential DM flux dPhi/dT
    :param T_max: Upper DM kinetic energy integration limit
    :param material: Detector target material

    All dimensional quantities follow numericalunits conventions.
    Further kwargs are passed to scipy.integrate.quad.
    """

    if erec <= 0:
        raise ValueError("Recoil energy must be positive.")

    # Target nuclear mass and average atomic weight.
    m_N = mn(material)
    A = ATOMIC_WEIGHT[material]

    # Minimum DM kinetic energy required to produce erec.
    T_min = tmin_elastic(erec, mw, material)

    # Return zero if no DM particles in the considered energy range
    # can contribute to the requested recoil rate.
    if T_min >= T_max:
        return 0.0

    # Reduced masses following the wimprates SI convention.
    mu_N = reduced_mass(mw, m_N)
    mu_n = reduced_mass(mw, nu.amu)

    # Coherent SI nuclear cross section at zero momentum transfer.
    sigma_N = sigma_nucleon * A**2 * (mu_N / mu_n)**2

    # Account for the loss of nuclear coherence.
    F2 = helm_form_factor_squared(erec, A)

    def integrand(x):

        # Logarithmic change of variable for numerical integration
        # over a broad energy range: x = ln(T / T_min).
        T = T_min * np.exp(x)

        # Maximum relativistic recoil energy.
        E_max = e_max_energy(T, mw, m_N)

        # Differential DM-nucleus scattering cross section.
        dsigma = sigma_N * F2 / E_max

        # Multiply flux by differential cross section.
        # The factor T accounts for the Jacobian dT = T dx.
        return energy_flux(T) * dsigma * T

    # Integrate over incoming DM kinetic energies.
    integral = quad(
        integrand, 0, np.log(T_max / T_min), **kwargs
    )[0]

    # Convert the rate per nucleus to the rate per detector mass.
    return integral / m_N

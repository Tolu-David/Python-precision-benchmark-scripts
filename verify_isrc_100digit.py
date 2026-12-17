import mpmath as _mpmath

# Normalize old and new mpmath APIs to one numeric context. All calculations
# below use this context, so mp.mpf/mp.gamma/mp.matrix are always consistent.
mp = getattr(_mpmath, "mp", _mpmath)
mp.dps = 100

def solve_monomial_100digit(N, l, alpha, beta, lam, hbar2_over_2mu=None):
    """
    Solves the radial Schrodinger equation for V(r) = -alpha/r - beta/sqrt(r)
    in the non-orthogonal monomial basis phi_i(r) = r^(l+1+i) * exp(-lam*r/2)
    using 100-digit arithmetic.
    """
    if hbar2_over_2mu is None:
        hbar2_over_2mu = mp.mpf('0.5')

    lam = mp.mpf(lam)
    alpha = mp.mpf(alpha)
    beta = mp.mpf(beta)
    kin_prefac = mp.mpf(hbar2_over_2mu)

    S = mp.matrix(N, N)
    H = mp.matrix(N, N)

    for i in range(N):
        for j in range(i, N):
            m = i + j
            # Overlap integral S_ij = <phi_i | phi_j>
            S_ij = mp.gamma(2*l + m + 3) / (lam ** (2*l + m + 3))

            # Kinetic + positive centrifugal integral T_ij
            bracket = (
                (l + 1 + i) * (l + 1 + j)
                + l * (l + 1)
                - mp.mpf(2*l + m + 2) * mp.mpf(2*l + m + 1) / 4
            )
            T_ij = kin_prefac * (mp.gamma(2*l + m + 1) / (lam ** (2*l + m + 1))) * bracket

            # Coulomb integral J_ij = <phi_i | 1/r | phi_j>
            J_ij = mp.gamma(2*l + m + 2) / (lam ** (2*l + m + 2))

            # Inverse-square-root integral M_ij = <phi_i | 1/sqrt(r) | phi_j>
            M_ij = mp.gamma(2*l + m + mp.mpf('2.5')) / (lam ** (2*l + m + mp.mpf('2.5')))

            H_ij = T_ij - alpha * J_ij - beta * M_ij

            S[i, j] = S[j, i] = S_ij
            H[i, j] = H[j, i] = H_ij

    # Transform generalized eigenproblem H*c = E*S*c via Cholesky S = L*L^T
    L_chol = mp.cholesky(S)
    L_inv = mp.inverse(L_chol)
    H_tilde = L_inv * H * L_inv.T

    # Solve symmetric eigenproblem in 100-digit precision
    evals, _ = mp.eigsy(H_tilde)
    return sorted(evals)

print("=== TEST 1: HYDROGEN LIMIT (eps = 0, l = 0, N = 30, lam = 1) ===")
E_hyd = solve_monomial_100digit(N=30, l=0, alpha=1, beta=0, lam=1)
for n in range(4):
    exact = -mp.mpf(1) / (2 * (n + 1)**2)
    err = abs(E_hyd[n] - exact)
    print(f"n={n}: computed = {mp.nstr(E_hyd[n], 12)} | exact = {mp.nstr(exact, 12)} | err = {mp.nstr(err, 3)}")

print("\n=== TEST 2: PURE ISRC BENCHMARK (alpha = 0, beta = 1, hbar=2*mu=1, l = 0, N = 36) ===")
published_fernandez = [mp.mpf('-0.438041'), mp.mpf('-0.263203'), mp.mpf('-0.197558'), mp.mpf('-0.161705')]
E_pure = solve_monomial_100digit(N=36, l=0, alpha=0, beta=1, lam=mp.mpf('0.8'), hbar2_over_2mu=mp.mpf('1.0'))
for n in range(4):
    diff = abs(E_pure[n] - published_fernandez[n])
    print(f"n={n}: computed = {mp.nstr(E_pure[n], 8)} | published = {published_fernandez[n]} | diff = {mp.nstr(diff, 3)}")

print("\n=== TEST 3: 100-DIGIT MIXED ISRC BENCHMARKS (Table 3.3, N = 30, lam = 1) ===")
cases = [
    (0, mp.mpf('0.5'), "l=0, eps=0.5"),
    (0, mp.mpf('1.0'), "l=0, eps=1.0"),
    (1, mp.mpf('0.5'), "l=1, eps=0.5"),
]
for l_val, eps_val, label in cases:
    E_mix = solve_monomial_100digit(N=30, l=l_val, alpha=1, beta=eps_val, lam=1)
    vals = "  ".join(mp.nstr(E_mix[n], 10) for n in range(4))
    print(f"{label:12s} -> n=0..3: {vals}")

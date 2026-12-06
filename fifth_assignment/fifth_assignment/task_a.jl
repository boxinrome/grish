using Printf
using LinearAlgebra
using Plots 
using Unitful
# packet should move

const n = 100
const ħ = 1.054571817e-34u"J*s"
const dx = 2.0 / n * 1.0u"nm"
const dt = 1e-17u"s"
const nt = 200
const tol = 1e-6
const max_iter = 100
const V = 0.0u"eV"
const E = 1.0u"eV"
const m = 9.1093837e-31u"kg"

# k = uconvert(u"m^-1", sqrt(2 * m * E / (ħ^2)))
# k_L = uconvert(u"m^-1", sqrt(2 * m * (E - V) / (ħ^2)))
R = uconvert(NoUnits, 4 * m * (dx)^2 / (ħ * dt))
κ = uconvert(NoUnits, V * dt / (2 * ħ))
A = (1 + im * κ) * (1 + im * κ + im * 4 / R)
B = (1 + κ^2 + 4 * κ / R)
C = (1 - im * κ) * (1 - im * κ - im * 4 / R)
μ = R / sqrt(R^2 + 16)
ϕ = atan(4 / R)
α = im / 2 * (R^2 * (R^2+16))^(1//4) * exp(im * ϕ * 0.5)

C2(dx) = uconvert(NoUnits, 1 + im * (2/R + κ))
C1(dx) = - uconvert(NoUnits, im / R)
C3(dx) = - uconvert(NoUnits, im / R)

function sum_psi(n, j, psi)
    sum = 0.0
    for l in 1:n
        sum += s(n+1-l) * psi[j, l]
    end
    return sum
end

function P(n, μ)
    # same recurrence as before, but iterative (the recursive version is exponential in n)
    if n < 0
        return 0.0
    elseif n == 0
        return 1.0
    end
    p_prev, p_cur = 1.0, μ          # P_0, P_1
    for k in 2:n
        p_prev, p_cur = p_cur, ((2*k-1) * μ * p_cur - (k-1) * p_prev) / k
    end
    return p_cur
end

function s(i)
    if i == 0
        return (1 - im * R/2) + α * exp(-im * i * ϕ) * (P(i,μ) - P(i-2, μ))/(2*i-1)
    elseif i == 1
        return (1 + im * R/2) + α * exp(-im * i * ϕ) * (P(i, μ) - P(i-2, μ))/(2*i-1)
    else 
        return α * exp(-im * i * ϕ) * (P(i, μ) - P(i-2, μ))/(2*i-1)
    end
end

@inline function solveMatrix!(a, c, b, f, x, start_idx::Int, end_idx::Int)
    for i in start_idx+1:end_idx
        m = a[i] / c[i-1]
        c[i] -= m * b[i-1]
        f[i] -= m * f[i-1]
    end
    for i in start_idx:end_idx
        c[i] = 1.0 / c[i]
    end
    x[end_idx] = f[end_idx] * c[end_idx]
    for i in end_idx-1:-1:start_idx
        x[i] = (f[i] - b[i] * x[i+1]) * c[i]
    end
end

function main()
    f      = zeros(ComplexF64, n+2)
    A_down = zeros(ComplexF64, n+2)
    A_main = zeros(ComplexF64, n+2)
    A_up   = zeros(ComplexF64, n+2)
    
    # Array index i = 1..n+2 holds ψ_{i-1}, i.e. ψ_0 ... ψ_{n+1}:
    #   i = 2..n+1  -> the n unknowns ψ_1..ψ_n of the regular equations
    #   i = 1, n+2  -> boundary points ψ_0, ψ_{n+1}, tied to ψ_1, ψ_n by the transparent conditions
    # => n regular equations + 2 boundary equations = n+2 equations
    ψ = zeros(ComplexF64, n+2, nt)
    xs = ustrip.(u"nm", (0:n+1) .* dx)

    # initial Gaussian wave packet moving to the right (kept away from the boundaries)
    k0 = ustrip(u"nm^-1", uconvert(u"nm^-1", sqrt(2 * m * E) / ħ))
    x0, σ = 1.0, 0.25   # nm
    ψ[:, 1] .= exp.(-(xs .- x0).^2 ./ (2σ^2)) .* exp.(im .* k0 .* xs)

    for l in 2:nt
        # the system is linear, so one tridiagonal solve per time step is enough
        A_main[1] = -s(0)
        A_up[1] = 1.0
        f[1] = sum_psi(l-1, 1, ψ) - ψ[2, l-1]

        for j in 2:n+1
            A_down[j] = C1(dx)
            A_up[j]   = C3(dx)
            A_main[j] = C2(dx)
            # right-hand side uses the OLD time level l-1
            f[j] = im / R * (ψ[j-1, l-1] + ψ[j+1, l-1]) + (1 - im * (2/R + κ)) * ψ[j, l-1]
        end
        A_main[n+2] = -s(0)
        A_down[n+2] = 1.0
        f[n+2] = sum_psi(l-1, n+2, ψ) - ψ[n+1, l-1]

        A_main_copy = copy(A_main)
        f_copy      = copy(f)

        solveMatrix!(A_down, A_main_copy, A_up, f_copy, view(ψ, :, l), 1, n+2)
    end

    for i in 1:max(1, n ÷ 10):n+2
        @printf("ψ(%.3f nm) = %.6f %+.6fi\n", xs[i], real(ψ[i, nt]), imag(ψ[i, nt]))
    end

    # animation of |ψ|² over time
    ymax = 1.1 * maximum(abs2.(ψ))
    anim = @animate for l in 1:nt
        t_ps = ustrip(u"ps", (l - 1) * dt)
        plot(xs, abs2.(ψ[:, l]), label="|ψ|²", linewidth=2,
             xlabel="x (nm)", ylabel="|ψ|²", ylims=(0, ymax),
             title=@sprintf("t = %.3g ps (step %d/%d)", t_ps, l, nt))
    end
    gif(anim, "anim_task_a.gif", fps=5)
end

main()
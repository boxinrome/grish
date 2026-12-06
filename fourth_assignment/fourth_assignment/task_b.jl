using Printf
using LinearAlgebra
using Plots 
using Unitful

const n = 1000
const ħ = 1.054571817e-34u"J*s"
const dx = 10.0 / n * 1.0u"nm"
const tol = 1e-6
const max_iter = 100
const V = 0.0u"eV"
const E = 1.0u"eV"
const m = 9.1093837e-31u"kg"

k = uconvert(u"m^-1", acos(uconvert(NoUnits, 1 - m * E * dx^2 / ħ^2)) / dx)
k_L = uconvert(u"m^-1", acos(uconvert(NoUnits, 1 - m * (E-V) * dx^2 / ħ^2)) / dx)
q_1 = exp(uconvert(NoUnits, im * k * dx))

C2(dx) = uconvert(NoUnits, - 2 * (1 + V * m * dx^2 / ħ^2 - E * m * dx^2 / ħ^2))
C1(dx) = 1
C3(dx) = 1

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
    f      = zeros(ComplexF64, n)
    A_down = zeros(ComplexF64, n)
    A_main = zeros(ComplexF64, n)
    A_up   = zeros(ComplexF64, n)
    
    ψ = ones(ComplexF64, n)
    
    
    for j in 1:n
        f[j] = 0.0
        A_down[j] = C1(dx)
        A_up[j]   = C3(dx)
        A_main[j] = C2(dx)
    end
    A_main[1] += uconvert(NoUnits, q_1)
    A_main[n] += uconvert(NoUnits, q_1)
    f[1] =  uconvert(NoUnits, q_1 - 1/q_1)

    A_main_copy = copy(A_main)
    f_copy      = copy(f)

    solveMatrix!(A_down, A_main_copy, A_up, f_copy, ψ, 1, n)
    
    xs = ustrip.(u"nm", (1:n) .* dx)
    #ψ ./= norm(ψ) * sqrt(ustrip(dx))
    for i in 1:max(1, n ÷ 10):n
        @printf("ψ(%.3f nm) = %.6f %+.6fi\n", xs[i], real(ψ[i]), imag(ψ[i]))
    end

    
    plot(xs, abs2.(ψ), label="|ψ|²", linewidth=2,
     xlabel="x (nm)", ylabel="|ψ|²", ylims=(0.9999,1.0006))
    savefig("plot_task_b.png")
end

main()

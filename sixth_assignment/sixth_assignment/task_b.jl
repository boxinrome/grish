using Printf, Plots, Unitful

const n  = 1000
const nt = 800
const ħ_ = 1.054571817e-34
const m_ = 9.1093837e-31
const dx_ = 10e-9 / n                       # m
const dt_ = 1e-17                           # s
const V0  = ustrip(u"J/m^2", 0.0u"eV/nm^2")
const E_  = ustrip(u"J", 4.0u"eV")
const R = 2m_*dx_^2/(ħ_*dt_)
const W = 2m_*dx_^2/ħ_^2


# absorbing layer (complex scaling)
const xL = 5e-9                             # m, start of absorber
const σ0 = 0.03e18                          # 1/m^2
const w0 = 1.0                              # only σ0/w0 matters
sfun(x)  = 1 + im*(σ0/w0)*max(x - xL, 0.0)^2          # s = dx̃/dx
x̃fun(x)  = x + im*(σ0/(3w0))*max(x - xL, 0.0)^3       # x̃ = ∫ s dx

function solveMatrix!(a, c, b, f, x, s::Int, e::Int)
    for i in s+1:e
        fac = a[i] / c[i-1]
        c[i] -= fac * b[i-1]
        f[i] -= fac * f[i-1]
    end
    for i in s:e; c[i] = 1.0 / c[i]; end
    x[e] = f[e] * c[e]
    for i in e-1:-1:s
        x[i] = (f[i] - b[i]*x[i+1]) * c[i]
    end
end

function main()
    xm = (0:n-1) .* dx_
    xs = xm .* 1e9
    V  = @. -im * V0 * xm^2
    k  = sqrt(2m_*E_) / ħ_
    x0, σ = 2e-9, 0.5e-9 
    x̃ = x̃fun.(xm)

    ψ = zeros(ComplexF64, n, nt)
    ψ[:, 1] .= @. exp(-(xm - x0)^2 / (2σ^2)) * exp(im*k*x̃)
    ψ[1, 1] = ψ[n, 1] = 0
    norm0 = sqrt(sum(abs2, ψ[:, 1]) * dx_*1e9)

    s   = sfun.(xm)
    a   = [1/sfun(xm[j] + dx_/2) for j in 1:n]
    b   = [1/sfun(xm[j] - dx_/2) for j in 1:n]
    Llo = b ./ s
    Lup = a ./ s
    Ldi = -(a .+ b) ./ s

    A_down = copy(Llo)
    A_up   = copy(Lup)
    A_main = @. Ldi - W*V + 2im*R
    A_main[1] = A_main[n] = 1
    A_up[1] = 0; A_down[n] = 0
    f = zeros(ComplexF64, n)

    for i in 2:nt
        p = view(ψ, :, i-1)
        for j in 2:n-1
            f[j] = -(Llo[j]*p[j-1] + Ldi[j]*p[j] + Lup[j]*p[j+1]) + (W*V[j] + 2im*R)*p[j]
        end
        f[1] = f[n] = 0
        solveMatrix!(A_down, copy(A_main), A_up, f, view(ψ, :, i), 1, n)
    end

    ψ ./= norm0
    ymax = 1.1 * maximum(abs2, ψ)
    anim = @animate for l in 1:10:nt
        t_fs = (l-1) * dt_ * 1e15
        plot(xs, abs2.(ψ[:, l]), label="|ψ|²", linewidth=2,
             xlabel="x (nm)", ylabel="|ψ|² (nm⁻¹)", ylims=(0, ymax),
             title=@sprintf("t = %.3g fs (step %d/%d)", t_fs, l, nt))
        vline!([xL*1e9], color=:red, linestyle=:dash, label="absorber start")
    end
    gif(anim, "anim_task_b.gif", fps=15)
end

main()
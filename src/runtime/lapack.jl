# LAPACK, for what LinearAlgebra's factorizations call: LU (`getrf`, `getrs`, `getri`),
# Cholesky (`potrf`, `potrs`), QR and the least squares of `\`, symmetric and Hermitian
# eigenvalues (`syevr`, `heevr`), triangular solves (`trtrs`) and copies (`lacpy`), on real
# and complex elements; Bunch-Kaufman (`sytrf`, `sytrs` and their rook variants) and SVD on
# real ones; with unblocked algorithms over the BLAS kernels (`blas.jl`). Outputs (`info`,
# pivots) are written through their arguments. Results can differ from an optimized
# LAPACK's in their last bits.

module LAPACK

using ..BLAS: ArrayArg, ld, st!, elem, setelem!, herelem, notrans, isupper, trsm!, elements_norm, abs1

setinfo!(info, v::Int) = st!(info, 1, v)

function swaprows!(A, lda::Int, p::Int, q::Int, n::Int)
    for j in 1:n
        a = elem(A, lda, p, j)
        setelem!(A, lda, p, j, elem(A, lda, q, j))
        setelem!(A, lda, q, j, a)
    end
end

"`getrf`: A = P L U with partial pivoting; `info` > 0 at the first zero pivot."
function getrf!(m::Int, n::Int, A::ArrayArg{T}, lda::Int, ipiv::ArrayArg{Int}, info) where {T}
    inf = 0
    for j in 1:min(m, n)
        # the pivot: the first element of largest `abs1` in the column
        p, big = j, abs1(elem(A, lda, j, j))
        for i in j+1:m
            a = abs1(elem(A, lda, i, j))
            a > big && (p = i; big = a)
        end
        st!(ipiv, j, p)
        piv = elem(A, lda, p, j)
        if piv != 0
            p != j && swaprows!(A, lda, j, p, n)
            for i in j+1:m
                setelem!(A, lda, i, j, elem(A, lda, i, j) / piv)
            end
        elseif inf == 0
            inf = j
        end
        for jj in j+1:n
            a = elem(A, lda, j, jj)
            a == 0 && continue
            for i in j+1:m
                setelem!(A, lda, i, jj, elem(A, lda, i, jj) - elem(A, lda, i, j) * a)
            end
        end
    end
    setinfo!(info, inf)
end

"`getrs`: solve op(A) X = B with the factors of `getrf`, X overwriting B."
function getrs!(trans::UInt8, n::Int, nrhs::Int, A::ArrayArg{T}, lda::Int, ipiv::ArrayArg{Int},
                B::ArrayArg{T}, ldb::Int, info) where {T}
    setinfo!(info, 0)
    (n == 0 || nrhs == 0) && return
    U8 = UInt8
    if notrans(trans)
        for i in 1:n
            p = ld(ipiv, i)
            p != i && swaprows!(B, ldb, i, p, nrhs)
        end
        trsm!(U8('L'), U8('L'), U8('N'), U8('U'), n, nrhs, one(T), A, lda, B, ldb)
        trsm!(U8('L'), U8('U'), U8('N'), U8('N'), n, nrhs, one(T), A, lda, B, ldb)
    else
        trsm!(U8('L'), U8('U'), trans, U8('N'), n, nrhs, one(T), A, lda, B, ldb)
        trsm!(U8('L'), U8('L'), trans, U8('U'), n, nrhs, one(T), A, lda, B, ldb)
        for i in n:-1:1
            p = ld(ipiv, i)
            p != i && swaprows!(B, ldb, i, p, nrhs)
        end
    end
end

"`getri`: the inverse from the factors of `getrf` (a workspace query where `lwork` is -1)."
function getri!(n::Int, A::ArrayArg{T}, lda::Int, ipiv::ArrayArg{Int}, work::ArrayArg{T},
                lwork::Int, info) where {T}
    if lwork == -1
        st!(work, 1, T(max(1, n)))
        setinfo!(info, 0)
        return
    end
    for i in 1:n
        if elem(A, lda, i, i) == 0
            setinfo!(info, i)
            return
        end
    end
    # solve A X = I into a copy, then copy back
    X = zeros(T, n * n)
    for i in 1:n
        X[i + (i - 1) * n] = one(T)
    end
    getrs!(UInt8('N'), n, n, A, lda, ipiv, X.ref, n, info)
    for j in 1:n, i in 1:n
        setelem!(A, lda, i, j, X[i + (j - 1) * n])
    end
    setinfo!(info, 0)
end

"`potrf`: the Cholesky factor (A = UᴴU or L Lᴴ) in the `uplo` triangle; `info` > 0 at the
first pivot that is not positive. (A NaN one is not reported, as OpenBLAS's, which Julia
runs natively, does not: the factor has NaNs from there on. The reference LAPACK reports it.)"
function potrf!(uplo::UInt8, n::Int, A::ArrayArg{T}, lda::Int, info) where {T}
    up = isupper(uplo)
    # (the factor's element (k, j) of the stored triangle)
    f(k, j) = up ? elem(A, lda, k, j) : elem(A, lda, j, k)
    for j in 1:n
        s = real(elem(A, lda, j, j))
        for k in 1:j-1
            s -= abs2(f(k, j))
        end
        if s <= 0
            setelem!(A, lda, j, j, T(s))
            setinfo!(info, j)
            return
        end
        d = sqrt(s)
        setelem!(A, lda, j, j, T(d))
        for i in j+1:n
            t = up ? elem(A, lda, j, i) : elem(A, lda, i, j)
            for k in 1:j-1
                t -= conj(f(k, j)) * f(k, i)
            end
            up ? setelem!(A, lda, j, i, t / d) : setelem!(A, lda, i, j, t / d)
        end
    end
    setinfo!(info, 0)
end

"`potrs`: solve A X = B with the Cholesky factor of `potrf`."
function potrs!(uplo::UInt8, n::Int, nrhs::Int, A::ArrayArg{T}, lda::Int, B::ArrayArg{T},
                ldb::Int, info) where {T}
    setinfo!(info, 0)
    U8 = UInt8
    if isupper(uplo)
        trsm!(U8('L'), U8('U'), U8('C'), U8('N'), n, nrhs, one(T), A, lda, B, ldb)
        trsm!(U8('L'), U8('U'), U8('N'), U8('N'), n, nrhs, one(T), A, lda, B, ldb)
    else
        trsm!(U8('L'), U8('L'), U8('N'), U8('N'), n, nrhs, one(T), A, lda, B, ldb)
        trsm!(U8('L'), U8('L'), U8('C'), U8('N'), n, nrhs, one(T), A, lda, B, ldb)
    end
end

"`trtrs`: solve op(A) X = B for a triangular A; `info` > 0 at a zero on its diagonal."
function trtrs!(uplo::UInt8, trans::UInt8, diag::UInt8, n::Int, nrhs::Int, A::ArrayArg{T}, lda::Int,
                B::ArrayArg{T}, ldb::Int, info) where {T}
    if !(diag == UInt8('U') || diag == UInt8('u'))
        for i in 1:n
            if elem(A, lda, i, i) == 0
                setinfo!(info, i)
                return
            end
        end
    end
    trsm!(UInt8('L'), uplo, trans, diag, n, nrhs, one(T), A, lda, B, ldb)
    setinfo!(info, 0)
end

"`lacpy`: B := A, its `uplo` triangle or all of it."
function lacpy!(uplo::UInt8, m::Int, n::Int, A::ArrayArg{T}, lda::Int, B::ArrayArg{T}, ldb::Int) where {T}
    for j in 1:n
        rows = isupper(uplo) ? (1:min(j, m)) : (uplo == UInt8('L') || uplo == UInt8('l')) ? (j:m) : (1:m)
        for i in rows
            setelem!(B, ldb, i, j, elem(A, lda, i, j))
        end
    end
end

## QR

# a Householder reflector for the `n` values `alpha` and `x[k]` = A[i(k), j(k)] (k = 1:n-1):
# (beta, tau) with Hᴴ [alpha; x] = [beta; 0], beta real, H = I - tau [1; v] [1; v]ᴴ, x
# overwritten by v
function larfg!(n::Int, alpha::T, A, lda::Int, i, j) where {T}
    x(k) = elem(A, lda, i(k), j(k))
    scalx!(f) = for k in 1:n-1
        setelem!(A, lda, i(k), j(k), f * x(k))
    end
    xnorm = elements_norm(x, T, n - 1)
    xnorm == 0 && imag(alpha) == 0 && return alpha, zero(T)
    beta = -copysign(hypot(real(alpha), imag(alpha), xnorm), real(alpha))
    # a beta too small for 1 / (alpha - beta): the values scaled up first, beta back down after
    # (`dlarfg`'s)
    R = real(T)
    safmin = floatmin(R) / (eps(R) / 2)
    knt = 0
    if abs(beta) < safmin
        while true
            knt += 1
            scalx!(inv(safmin))
            beta *= inv(safmin)
            alpha *= inv(safmin)
            (abs(beta) < safmin && knt < 20) || break
        end
        xnorm = elements_norm(x, T, n - 1)
        beta = -copysign(hypot(real(alpha), imag(alpha), xnorm), real(alpha))
    end
    tau = (beta - alpha) / beta
    scalx!(one(T) / (alpha - beta))
    for _ in 1:knt
        beta *= safmin
    end
    return T(beta), tau
end

# C[r0:r1, c0:c1] := (I - tau v vᴴ) C[...] where v = [1; V[i+1:i+len-1, j]] (rows of C from
# r0), the reflector of column `j` of the factor `V` from row `i`
function reflect_left!(C, ldc::Int, r0::Int, r1::Int, c0::Int, c1::Int, tau::T, V, ldv::Int, i::Int, j::Int) where {T}
    tau == 0 && return
    for c in c0:c1
        w = elem(C, ldc, r0, c)
        for q in 1:r1-r0
            w += conj(elem(V, ldv, i + q, j)) * elem(C, ldc, r0 + q, c)
        end
        w *= tau
        setelem!(C, ldc, r0, c, elem(C, ldc, r0, c) - w)
        for q in 1:r1-r0
            setelem!(C, ldc, r0 + q, c, elem(C, ldc, r0 + q, c) - w * elem(V, ldv, i + q, j))
        end
    end
end

# C[r0:r1, c0:c1] := C[...] (I - tau v vᴴ), v = [1; V[i+1:i+len-1, j]] over the columns from c0
function reflect_right!(C, ldc::Int, r0::Int, r1::Int, c0::Int, c1::Int, tau::T, V, ldv::Int, i::Int, j::Int) where {T}
    tau == 0 && return
    for r in r0:r1
        w = elem(C, ldc, r, c0)
        for q in 1:c1-c0
            w += elem(C, ldc, r, c0 + q) * elem(V, ldv, i + q, j)
        end
        w *= tau
        setelem!(C, ldc, r, c0, elem(C, ldc, r, c0) - w)
        for q in 1:c1-c0
            setelem!(C, ldc, r, c0 + q, elem(C, ldc, r, c0 + q) - w * conj(elem(V, ldv, i + q, j)))
        end
    end
end

function swapcols!(A, lda::Int, p::Int, q::Int, m::Int)
    for i in 1:m
        a = elem(A, lda, i, p)
        setelem!(A, lda, i, p, elem(A, lda, i, q))
        setelem!(A, lda, i, q, a)
    end
end

# the 2-norm of A[i0:m, j]
colnorm(A::ArrayArg{T}, lda::Int, i0::Int, m::Int, j::Int) where {T} =
    elements_norm(k -> elem(A, lda, i0 + k - 1, j), T, m - i0 + 1)

"`geqp3`: A P = Q R with column pivoting (`dlaqp2`'s), the columns marked in `jpvt` first."
# (of complex elements, with a real workspace, not needed here)
geqp3!(m::Int, n::Int, A::ArrayArg{<:Complex}, lda::Int, jpvt::ArrayArg{Int}, tau::ArrayArg, work::ArrayArg,
       lwork::Int, rwork::ArrayArg{<:Real}, info) = geqp3!(m, n, A, lda, jpvt, tau, work, lwork, info)
function geqp3!(m::Int, n::Int, A::ArrayArg{T}, lda::Int, jpvt::ArrayArg{Int}, tau::ArrayArg{T},
                work::ArrayArg{T}, lwork::Int, info) where {T}
    setinfo!(info, 0)
    if lwork == -1
        st!(work, 1, T(3n + 1))
        return
    end
    # the columns marked first, in order
    nfxd = 0
    for j in 1:n
        if ld(jpvt, j) != 0
            nfxd += 1
            if j != nfxd
                swapcols!(A, lda, j, nfxd, m)
                st!(jpvt, j, ld(jpvt, nfxd))
                st!(jpvt, nfxd, j)
            else
                st!(jpvt, j, j)
            end
        else
            st!(jpvt, j, j)
        end
    end
    R = real(T)
    vn1 = zeros(R, n)
    vn2 = zeros(R, n)
    for j in nfxd+1:n
        vn1[j] = vn2[j] = colnorm(A, lda, 1, m, j)
    end
    tol3z = sqrt(eps(R))
    for i in 1:min(m, n)
        if i > nfxd
            # the free column of largest remaining norm
            pvt, big = i, vn1[i]
            for j in i+1:n
                vn1[j] > big && (pvt = j; big = vn1[j])
            end
            if pvt != i
                swapcols!(A, lda, pvt, i, m)
                p = ld(jpvt, pvt); st!(jpvt, pvt, ld(jpvt, i)); st!(jpvt, i, p)
                vn1[pvt] = vn1[i]; vn2[pvt] = vn2[i]
            end
        end
        beta, t = larfg!(m - i + 1, elem(A, lda, i, i), A, lda, k -> i + k, k -> i)
        setelem!(A, lda, i, i, beta)
        st!(tau, i, t)
        # (Hᴴ applied)
        i < n && reflect_left!(A, lda, i, m, i + 1, n, conj(t), A, lda, i, i)
        # the norms of the rest of the free columns, recomputed where cancellation lost them
        for j in max(i, nfxd)+1:n
            vn1[j] == 0 && continue
            temp = max(one(R) - (abs(elem(A, lda, i, j)) / vn1[j])^2, zero(R))
            if temp * (vn1[j] / vn2[j])^2 <= tol3z
                vn1[j] = vn2[j] = i < m ? colnorm(A, lda, i + 1, m, j) : zero(R)
            else
                vn1[j] *= sqrt(temp)
            end
        end
    end
end

# the order of applying k reflectors H(1)...H(k): forward for Qᵀ C and C Q
reflector_order(left::Bool, notran::Bool, k::Int) = (left != notran) ? (1:k) : (k:-1:1)

"`ormqr` (`unmqr`): C := Q C, Qᴴ C, C Q or C Qᴴ, Q from the reflectors of `geqrf`/`geqp3` in A."
function ormqr!(side::UInt8, trans::UInt8, m::Int, n::Int, k::Int, A::ArrayArg{T}, lda::Int,
                tau::ArrayArg{T}, C::ArrayArg{T}, ldc::Int, work::ArrayArg{T}, lwork::Int, info) where {T}
    setinfo!(info, 0)
    left = side == UInt8('L') || side == UInt8('l')
    if lwork == -1
        st!(work, 1, T(max(1, left ? n : m)))
        return
    end
    for i in reflector_order(left, notrans(trans), k)
        t = notrans(trans) ? ld(tau, i) : conj(ld(tau, i))
        left ? reflect_left!(C, ldc, i, m, 1, n, t, A, lda, i, i) :
               reflect_right!(C, ldc, 1, m, i, n, t, A, lda, i, i)
    end
end

"`tzrzf`: the upper trapezoidal m×n A (m ≤ n) to [R 0] Z, Z's reflectors in A's last n-m columns
(`zlatrz`'s: those of the conjugated rows, their taus conjugated)."
function tzrzf!(m::Int, n::Int, A::ArrayArg{T}, lda::Int, tau::ArrayArg{T}, work::ArrayArg{T},
                lwork::Int, info) where {T}
    setinfo!(info, 0)
    if lwork == -1
        st!(work, 1, T(max(1, m)))
        return
    end
    if m == n
        for i in 1:n
            st!(tau, i, zero(T))
        end
        return
    end
    l = n - m
    for i in m:-1:1
        # annihilate conj(A[i, n-l+1:n]) against conj(A[i, i])
        for q in 1:l
            setelem!(A, lda, i, n - l + q, conj(elem(A, lda, i, n - l + q)))
        end
        beta, t = larfg!(l + 1, conj(elem(A, lda, i, i)), A, lda, k -> i, k -> n - l + k)
        setelem!(A, lda, i, i, conj(beta))
        st!(tau, i, conj(t))
        # A[1:i-1, i:n] := A[...] (I - t v vᴴ), on column i and the last l
        t == 0 && continue
        for r in 1:i-1
            w = elem(A, lda, r, i)
            for q in 1:l
                w += elem(A, lda, r, n - l + q) * elem(A, lda, i, n - l + q)
            end
            w *= t
            setelem!(A, lda, r, i, elem(A, lda, r, i) - w)
            for q in 1:l
                setelem!(A, lda, r, n - l + q, elem(A, lda, r, n - l + q) - w * conj(elem(A, lda, i, n - l + q)))
            end
        end
    end
end

"`ormrz` (`unmrz`): C := Z C, Zᴴ C, C Z or C Zᴴ, Z from the reflectors of `tzrzf` (`l` columns each)."
function ormrz!(side::UInt8, trans::UInt8, m::Int, n::Int, k::Int, l::Int, A::ArrayArg{T}, lda::Int,
                tau::ArrayArg{T}, C::ArrayArg{T}, ldc::Int, work::ArrayArg{T}, lwork::Int, info) where {T}
    setinfo!(info, 0)
    left = side == UInt8('L') || side == UInt8('l')
    if lwork == -1
        st!(work, 1, T(max(1, left ? n : m)))
        return
    end
    nq = left ? m : n
    ja = nq - l + 1
    for i in reflector_order(left, notrans(trans), k)
        t = notrans(trans) ? ld(tau, i) : conj(ld(tau, i))
        t == 0 && continue
        v(q) = elem(A, lda, i, ja + q - 1)
        if left
            # rows i and m-l+1:m of C
            for c in 1:n
                w = elem(C, ldc, i, c)
                for q in 1:l
                    w += conj(v(q)) * elem(C, ldc, m - l + q, c)
                end
                w *= t
                setelem!(C, ldc, i, c, elem(C, ldc, i, c) - w)
                for q in 1:l
                    setelem!(C, ldc, m - l + q, c, elem(C, ldc, m - l + q, c) - w * v(q))
                end
            end
        else
            # columns i and n-l+1:n of C
            for r in 1:m
                w = elem(C, ldc, r, i)
                for q in 1:l
                    w += elem(C, ldc, r, n - l + q) * v(q)
                end
                w *= t
                setelem!(C, ldc, r, i, elem(C, ldc, r, i) - w)
                for q in 1:l
                    setelem!(C, ldc, r, n - l + q, elem(C, ldc, r, n - l + q) - w * conj(v(q)))
                end
            end
        end
    end
end

"`laic1`: one step of incremental condition estimation (LAPACK's `zlaic1`, case for case, of
which `dlaic1` is the real case): the largest (job 1) or smallest (job 2) singular value of
[L 0; wᴴ gamma] from `sest` of L."
function laic1!(job::Int, j::Int, X::ArrayArg{T}, sest::R, W::ArrayArg{T}, gamma::T,
                sestpr_out, s_out, c_out) where {R, T<:Union{R,Complex{R}}}
    epsl = eps(R) / 2
    alpha = zero(T)
    for k in 1:j
        alpha += conj(ld(X, k)) * ld(W, k)
    end
    absalp, absgam, absest = abs(alpha), abs(gamma), abs(sest)
    # (s, c) scaled to unit norm, and the estimate
    unit(s, c, sestpr) = (len = sqrt(abs2(s) + abs2(c)); (s / len, c / len, sestpr))
    s, c, sestpr = if job == 1
        if sest == 0
            s1 = max(absgam, absalp)
            s1 == 0 ? (zero(T), one(T), zero(R)) :
                (tmp = sqrt(abs2(alpha / s1) + abs2(gamma / s1)); (alpha / s1 / tmp, gamma / s1 / tmp, s1 * tmp))
        elseif absgam <= epsl * absest
            tmp = max(absest, absalp)
            (one(T), zero(T), tmp * sqrt((absest / tmp)^2 + (absalp / tmp)^2))
        elseif absalp <= epsl * absest
            absgam <= absest ? (one(T), zero(T), absest) : (zero(T), one(T), absgam)
        elseif absest <= epsl * absalp || absest <= epsl * absgam
            s1 = max(absgam, absalp)
            scl = sqrt(one(R) + (min(absgam, absalp) / s1)^2)
            ((alpha / s1) / scl, (gamma / s1) / scl, s1 * scl)
        else
            zeta1, zeta2 = absalp / absest, absgam / absest
            b = (one(R) - zeta1^2 - zeta2^2) / 2
            c2 = zeta1^2
            t = b > 0 ? c2 / (b + sqrt(b^2 + c2)) : sqrt(b^2 + c2) - b
            unit(-(alpha / absest) / t, -(gamma / absest) / (one(R) + t), sqrt(t + one(R)) * absest)
        end
    else
        if sest == 0
            sine, cosine = max(absgam, absalp) == 0 ? (one(T), zero(T)) : (-conj(gamma), conj(alpha))
            s1 = max(abs(sine), abs(cosine))
            unit(sine / s1, cosine / s1, zero(R))
        elseif absgam <= epsl * absest
            (zero(T), one(T), absgam)
        elseif absalp <= epsl * absest
            absgam <= absest ? (zero(T), one(T), absgam) : (one(T), zero(T), absest)
        elseif absest <= epsl * absalp || absest <= epsl * absgam
            if absgam <= absalp
                tmp = absgam / absalp
                scl = sqrt(one(R) + tmp^2)
                (-(conj(gamma) / absalp) / scl, (conj(alpha) / absalp) / scl, absest * (tmp / scl))
            else
                scl = sqrt(one(R) + (absalp / absgam)^2)
                (-(conj(gamma) / absgam) / scl, (conj(alpha) / absgam) / scl, absest / scl)
            end
        else
            zeta1, zeta2 = absalp / absest, absgam / absest
            norma = max(one(R) + zeta1^2 + zeta1 * zeta2, zeta1 * zeta2 + zeta2^2)
            if one(R) + 2 * (zeta1 - zeta2) * (zeta1 + zeta2) >= 0
                b = (zeta1^2 + zeta2^2 + one(R)) / 2
                c2 = zeta2^2
                t = c2 / (b + sqrt(abs(b^2 - c2)))
                unit((alpha / absest) / (one(R) - t), -(gamma / absest) / t, sqrt(t + 4 * epsl^2 * norma) * absest)
            else
                b = (zeta2^2 + zeta1^2 - one(R)) / 2
                c2 = zeta1^2
                t = b >= 0 ? -c2 / (b + sqrt(b^2 + c2)) : b - sqrt(b^2 + c2)
                unit(-(alpha / absest) / t, -(gamma / absest) / (one(R) + t), sqrt(one(R) + t + 4 * epsl^2 * norma) * absest)
            end
        end
    end
    st!(sestpr_out, 1, sestpr)
    st!(s_out, 1, s)
    st!(c_out, 1, c)
end

"`geqrt`: A = Q R with Q in blocks of `nb` reflectors, each with its compact WY factor T
(Q's block = I - V T Vᴴ), T's blocks side by side in its first `nb` rows."
function geqrt!(m::Int, n::Int, nb::Int, A::ArrayArg{T}, lda::Int, Tm::ArrayArg{T}, ldt::Int,
                work::ArrayArg{T}, info) where {T}
    setinfo!(info, 0)
    k = min(m, n)
    for i in 1:nb:k
        ib = min(k - i + 1, nb)
        for j in i:i+ib-1
            beta, t = larfg!(m - j + 1, elem(A, lda, j, j), A, lda, q -> j + q, q -> j)
            setelem!(A, lda, j, j, beta)
            # (Hᴴ applied)
            j < n && reflect_left!(A, lda, j, m, j + 1, n, conj(t), A, lda, j, j)
            # T[1:jj, j] of the block (dlarft, forward, columnwise): its diagonal is tau, above it
            # -tau T[1:jj-1, 1:jj-1] V[:, 1:jj-1]ᴴ v
            jj = j - i + 1
            setelem!(Tm, ldt, jj, j, t)
            for r in 1:jj-1
                # V[:, r]ᴴ v (both unit at their own first row, zero above)
                dotv = conj(elem(A, lda, j, i + r - 1))
                for q in j+1:m
                    dotv += conj(elem(A, lda, q, i + r - 1)) * elem(A, lda, q, j)
                end
                setelem!(Tm, ldt, r, j, -t * dotv)
            end
            for r in 1:jj-1
                acc = zero(T)
                for q in r:jj-1
                    acc += elem(Tm, ldt, r, i + q - 1) * elem(Tm, ldt, q, j)
                end
                setelem!(Tm, ldt, r, j, acc)
            end
        end
    end
end

"`gemqrt`: C := Q C, Qᴴ C, C Q or C Qᴴ, with Q's blocks from `geqrt` (V and T)."
function gemqrt!(side::UInt8, trans::UInt8, m::Int, n::Int, k::Int, nb::Int, V::ArrayArg{T}, ldv::Int,
                 Tm::ArrayArg{T}, ldt::Int, C::ArrayArg{T}, ldc::Int, work::ArrayArg{T}, info) where {T}
    setinfo!(info, 0)
    left = side == UInt8('L') || side == UInt8('l')
    notran = notrans(trans)
    blocks = collect(1:nb:k)
    # (Qᴴ C and C Q apply the blocks first to last)
    (left != notran) || reverse!(blocks)
    for i in blocks
        ib = min(k - i + 1, nb)
        # the block's V: rows i:nq, unit lower trapezoidal
        vv(q, r) = q < i + r - 1 ? zero(T) : q == i + r - 1 ? one(T) : elem(V, ldv, q, i + r - 1)
        tt(a, b) = elem(Tm, ldt, a, i + b - 1)
        if left
            # C[i:m, :] := (I - V T' Vᴴ) C, T' = T or Tᴴ: W = Vᴴ C, W = T' W, C -= V W, column by column
            for c in 1:n
                w = [sum(q -> conj(vv(q, r)) * elem(C, ldc, q, c), i:m; init=zero(T)) for r in 1:ib]
                w2 = [notran ? sum(b -> tt(a, b) * w[b], a:ib; init=zero(T)) :
                               sum(b -> conj(tt(b, a)) * w[b], 1:a; init=zero(T)) for a in 1:ib]
                for q in i:m
                    setelem!(C, ldc, q, c, elem(C, ldc, q, c) - sum(r -> vv(q, r) * w2[r], 1:ib; init=zero(T)))
                end
            end
        else
            # C[:, i:n] := C (I - V T' Vᴴ): W = C V, W = W T', C -= W Vᴴ, row by row
            for r0 in 1:m
                w = [sum(q -> elem(C, ldc, r0, q) * vv(q, r), i:n; init=zero(T)) for r in 1:ib]
                w2 = [notran ? sum(a -> w[a] * tt(a, b), 1:b; init=zero(T)) :
                               sum(a -> w[a] * conj(tt(b, a)), b:ib; init=zero(T)) for b in 1:ib]
                for q in i:n
                    setelem!(C, ldc, r0, q, elem(C, ldc, r0, q) - sum(r -> w2[r] * conj(vv(q, r)), 1:ib; init=zero(T)))
                end
            end
        end
    end
end

## symmetric and Hermitian eigenvalues, singular values (Jacobi's method)

# x·2^e, of each part of a complex x
scale2(x::Real, e::Int) = ldexp(x, e)
scale2(z::Complex, e::Int) = complex(ldexp(real(z), e), ldexp(imag(z), e))

# the power of 2 to scale the matrix X by so that its largest magnitude is 1, where it is out
# of the range in which sums of squares of its elements neither overflow nor underflow (else
# 0), as LAPACK scales: the eigenvalues are computed of X·2^e, the values unscaled after
function eigen_scale!(X::Matrix{T}) where {T}
    R = real(T)
    amax = maximum(abs, X; init=zero(R))
    rmin = sqrt(floatmin(R) / eps(R))
    (iszero(amax) || !isfinite(amax) || rmin <= amax <= inv(rmin)) && return 0
    e = -exponent(amax)
    X .= scale2.(X, e)
    return e
end

# the same for the one-sided method, which squares no element (the norms and the cosines are
# of scaled elements): a matrix of small elements is scaled up (its rotations are of
# subnormal numbers otherwise), one within a factor 1/eps of overflowing down by eps (to
# largest magnitude 1, the small elements of a matrix as [1e200 0; 0 1e-200] would underflow)
function jacobi_svd_scale!(X::Matrix{T}) where {T}
    amax = maximum(abs, X; init=zero(T))
    (iszero(amax) || !isfinite(amax)) && return 0
    e = amax < sqrt(floatmin(T) / eps(T)) ? -exponent(amax) :
        amax > floatmax(T) * eps(T) ? exponent(eps(T)) : 0
    e == 0 || (X .= ldexp.(X, e))
    return e
end

# the singular value s of the matrix scaled by 2^e, of the matrix itself: one that rounding
# alone took past the scaled largest number is the largest number, not infinite
function jacobi_svd_unscale(s::T, e::Int) where {T}
    x = ldexp(s, -e)
    return isinf(x) && s <= nextfloat(ldexp(floatmax(T), e)) ? floatmax(T) : x
end

# the norm of the column j of G, of elements scaled by its largest: their squares neither
# overflow nor underflow
function column_norm(G::Matrix{T}, j::Int) where {T}
    m = maximum(abs, view(G, :, j); init=zero(T))
    m == 0 && return m
    # (by a power of two, which rounds nothing; summed pairwise, as `sum`: a long column of
    # small elements is not rounded away)
    e = max(exponent(m), exponent(floatmin(T)) + 1)
    c = ldexp(one(T), -e)
    return ldexp(sqrt(sum(x -> (x * c)^2, view(G, :, j))), e)
end

# the sum of the magnitudes of the elements of the column j of G, over n
column_sum(G::Matrix{T}, j::Int, n::T) where {T} = sum(x -> abs(x / n), view(G, :, j))

# the exponent of the power of two that scales a column of norm n to about one (and not
# beyond what is a number, of a subnormal norm)
column_exponent(n::T) where {T} = max(exponent(n), exponent(floatmin(T)) + 1)

# the squares of the norms of the columns a and b of G and their product, of elements scaled
# by ca and cb (powers of two: nothing is rounded, and no square underflows or overflows),
# each summed with compensation (Neumaier's): the rounding of the terms of long columns
# does not add up to an angle
function column_dots(G::Matrix{T}, a::Int, b::Int, ca::T, cb::T) where {T}
    alpha = beta = gamma = zero(T)
    ra = rb = rg = zero(T)
    for i in axes(G, 1)
        x, y = G[i, a] * ca, G[i, b] * cb
        alpha, ra = compensated(alpha, ra, x^2)
        beta, rb = compensated(beta, rb, y^2)
        gamma, rg = compensated(gamma, rg, x * y)
    end
    return alpha + ra, beta + rb, gamma + rg
end
function compensated(s::T, r::T, x::T) where {T}
    t = s + x
    return t, r + (abs(s) >= abs(x) ? (s - t) + x : (x - t) + s)
end

# the sweeps of rotations after which Jacobi's method gives up (it converges quadratically:
# a matrix of finite elements takes about ten)
const JACOBI_SWEEPS = 100

# the eigenvalues (ascending) and eigenvectors (columns of V, n×n) of the symmetric or Hermitian
# n×n S, which is overwritten: Householder reflectors make it tridiagonal (LAPACK's `hetd2`), and QL
# rotations with implicit shifts diagonal (EISPACK's `imtql2`); and whether each eigenvalue came in
# `iterations` of these
function tridiagonal_eigen!(S::Matrix{T}, n::Int, iterations::Int=30) where {T}
    R = real(T)
    e = eigen_scale!(S)
    # `b[j]` is between the diagonal's elements j and j + 1
    b, taus, w = zeros(R, n), zeros(T, n), zeros(T, n)
    for j in 1:n-1
        # S := Hᴴ S H = S - v wᴴ - w vᴴ of the rows and columns r, H = I - tau v vᴴ, v kept in S[r, j]
        r = j+1:n
        beta, tau = larfg!(n - j, S[j+1, j], S.ref, n, k -> j + 1 + k, Returns(j))
        b[j], taus[j] = real(beta), tau
        tau == 0 && continue
        S[j+1, j] = one(T)
        for c in r
            w[c] = tau * sum(q -> conj(S[q, c]) * S[q, j], r)
        end
        half = tau / 2 * sum(q -> conj(w[q]) * S[q, j], r)
        for q in r
            w[q] -= half * S[q, j]
        end
        for c in r, q in r
            S[q, c] -= S[q, j] * conj(w[c]) + w[q] * conj(S[c, j])
        end
    end
    d = R[real(S[i, i]) for i in 1:n]
    V = T[i == j for i in 1:n, j in 1:n]
    for j in n-1:-1:1
        reflect_left!(V.ref, n, j + 1, n, j + 1, n, taus[j], S.ref, n, j + 1, j)
    end
    # less than the rounding of the largest elements
    negligible = eps(R) / 2 * maximum(j -> abs(d[j]) + abs(b[j]), 1:n; init=zero(R))
    converged = true
    for l in 1:n
        for iteration in 0:iterations
            # the block from l to m, where the first element beside the diagonal is negligible
            m = something(findfirst(k -> k == n || abs(b[k]) <= negligible, l:n)) + l - 1
            m == l && break
            iteration == iterations && (converged = false; break)
            # the shift: the eigenvalue of its first two rows that is nearer to d[l]
            g = (d[l+1] - d[l]) / 2b[l]
            g = d[m] - d[l] + b[l] / (g + copysign(hypot(g, one(R)), g))
            s, c, p = one(R), one(R), zero(R)
            i = m - 1
            while i >= l
                f, h = s * b[i], c * b[i]
                r = b[i+1] = hypot(f, g)
                r == 0 && break
                s, c = f / r, g / r
                g = d[i+1] - p
                r = (d[i] - g) * s + 2c * h
                p = s * r
                d[i+1] = g + p
                g = c * r - h
                @inbounds for k in 1:n
                    x, y = V[k, i], V[k, i+1]
                    V[k, i], V[k, i+1] = c * x - s * y, s * x + c * y
                end
                i -= 1
            end
            d[i+1] -= p
            # (not after a rotation of nothing, where the block splits)
            i < l && (b[l] = g)
            b[m] = zero(R)
        end
    end
    perm = sortperm(d)
    return ldexp.(d[perm], -e), V[:, perm], converged
end

"""`syevr`: the eigenvalues (ascending) and, with `jobz` 'V', eigenvectors of the symmetric
A (stored in its `uplo` triangle): all of them (`range` 'A'), those in (vl, vu] ('V'), or
the il-th to iu-th ('I'). A's triangle is destroyed. A workspace query where `lwork` or
`liwork` is -1. `info` is 1 where the iteration did not converge (LAPACK's: an internal error)."""
function syevr!(jobz::UInt8, range::UInt8, uplo::UInt8, n::Int, A::ArrayArg{T}, lda::Int,
                vl::T, vu::T, il::Int, iu::Int, abstol::T, m::ArrayArg{Int}, W::ArrayArg{T},
                Z::ArrayArg{T}, ldz::Int, isuppz::ArrayArg{Int}, work::ArrayArg{T}, lwork::Int,
                iwork::ArrayArg{Int}, liwork::Int, info) where {T}
    setinfo!(info, 0)
    if lwork == -1 || liwork == -1
        st!(work, 1, one(T))  # (no workspace is used)
        st!(iwork, 1, 1)
        return
    end
    selected_eigen!(jobz, range, uplo, n, A, lda, vl, vu, il, iu, m, W, Z, ldz, info)
end

"""`heevr`: `syevr` of a Hermitian A. (`vl`, `vu` and `abstol` are of A's element type, as
LinearAlgebra passes them: their real parts are what LAPACK reads.)"""
function heevr!(jobz::UInt8, range::UInt8, uplo::UInt8, n::Int, A::ArrayArg{T}, lda::Int,
                vl::T, vu::T, il::Int, iu::Int, abstol::T, m::ArrayArg{Int}, W::ArrayArg{R},
                Z::ArrayArg{T}, ldz::Int, isuppz::ArrayArg{Int}, work::ArrayArg{T}, lwork::Int,
                rwork::ArrayArg{R}, lrwork::Int, iwork::ArrayArg{Int}, liwork::Int, info) where {R, T<:Complex{R}}
    setinfo!(info, 0)
    if lwork == -1 || lrwork == -1 || liwork == -1
        st!(work, 1, one(T))  # (no workspace is used)
        st!(rwork, 1, one(R))
        st!(iwork, 1, 1)
        return
    end
    selected_eigen!(jobz, range, uplo, n, A, lda, real(vl), real(vu), il, iu, m, W, Z, ldz, info)
end

# the eigenvalues and vectors `syevr` and `heevr` select, of A's `uplo` triangle
function selected_eigen!(jobz::UInt8, range::UInt8, uplo::UInt8, n::Int, A::ArrayArg{T}, lda::Int,
                         vl::Real, vu::Real, il::Int, iu::Int, m::ArrayArg{Int}, W::ArrayArg,
                         Z::ArrayArg{T}, ldz::Int, info) where {T}
    S = Matrix{T}(undef, n, n)
    for j in 1:n, i in 1:n
        S[i, j] = herelem(A, lda, uplo, i, j)
    end
    w, V, converged = tridiagonal_eigen!(S, n)
    converged || setinfo!(info, 1)
    sel = range == UInt8('V') || range == UInt8('v') ? [k for k in 1:n if vl < w[k] <= vu] :
          range == UInt8('I') || range == UInt8('i') ? collect(il:iu) : collect(1:n)
    st!(m, 1, length(sel))
    for (k, j) in enumerate(sel)
        st!(W, k, w[j])
        if jobz == UInt8('V') || jobz == UInt8('v')
            for i in 1:n
                setelem!(Z, ldz, i, k, V[i, j])
            end
        end
    end
end

"""
    jacobi_svd(m, n, A, lda, fullu, fullv, sweeps=JACOBI_SWEEPS) -> (S, U, V, converged)

The singular values (descending) of the m×n A, and its left and right singular vectors: the
first min(m, n) of each, or all (`fullu`, `fullv`, completed to orthonormal bases), by
one-sided Jacobi rotations, and whether they converged in `sweeps` sweeps. Of an A with
elements that are not finite, the singular values are NaN (as LAPACK's), without iterating.
"""
function jacobi_svd(m::Int, n::Int, A::ArrayArg{T}, lda::Int, fullu::Bool, fullv::Bool,
                    sweeps::Int=JACOBI_SWEEPS) where {T}
    k = min(m, n)
    # (on Aᵀ if wider than tall: its columns are the rows)
    tall = m >= n
    p, q = tall ? (m, n) : (n, m)
    G = Matrix{T}(undef, p, q)
    for j in 1:q, i in 1:p
        G[i, j] = tall ? elem(A, lda, i, j) : elem(A, lda, j, i)
    end
    V = zeros(T, q, q)
    for i in 1:q
        V[i, i] = one(T)
    end
    finite = all(isfinite, G)
    e = jacobi_svd_scale!(G)
    # (the cosine of two columns that counts as none, as LAPACK's `gesvj`)
    tol = eps(T) * sqrt(T(p))
    converged = !finite
    for sweep in 1:(finite ? sweeps : 0)
        rotated = false
        for b in 2:q, a in 1:b-1
            na, nb = column_norm(G, a), column_norm(G, b)
            (na == 0 || nb == 0) && continue
            # (of each column scaled to a norm of about one: the columns are 2^d apart)
            ea, eb = column_exponent(na), column_exponent(nb)
            d = eb - ea
            alpha, beta, gamma = column_dots(G, a, b, ldexp(one(T), -ea), ldexp(one(T), -eb))
            # (a column of subnormal elements is orthogonal to another to what their
            # rounding to multiples of the smallest leaves of it)
            lim = tol
            if min(na, nb) < floatmin(T)
                sa, sb = column_sum(G, a, na), column_sum(G, b, nb)
                tiny = nextfloat(zero(T))
                lim += (tiny / nb) * sa + (tiny / na) * sb
            end
            (gamma == 0 || abs(gamma) <= lim * (sqrt(alpha) * sqrt(beta))) && continue
            zeta = (ldexp(beta, d) - ldexp(alpha, -d)) / (2gamma)
            t = zero(T)
            if isfinite(zeta)
                t = copysign(one(T), zeta) / (abs(zeta) + hypot(one(T), zeta))
            end
            if abs(t) < floatmin(T)
                # zeta overflows or the tangent underflows (a column small beside the
                # other): the tangent is 1 / 2zeta, tau over the 2^|d| of the columns. The
                # rotation leaves the large column as it is and takes from the small one its
                # projection on it (as `gesvj`'s; the product is scaled, not the element,
                # which may underflow)
                tau = gamma / (d >= 0 ? beta - ldexp(alpha, -2d) : ldexp(beta, 2d) - alpha)
                t = ldexp(tau, -abs(d))
                for i in 1:p
                    d >= 0 ? (G[i, a] -= ldexp(tau * ldexp(G[i, b], -2), 2 - d)) :
                             (G[i, b] += ldexp(tau * ldexp(G[i, a], -2), 2 + d))
                end
                for i in 1:q
                    va, vb = V[i, a], V[i, b]
                    V[i, a] = va - t * vb
                    V[i, b] = vb + t * va
                end
                rotated = true
                continue
            end
            t == 0 && continue
            rotated = true
            c = one(T) / sqrt(one(T) + t^2)
            s = c * t
            for i in 1:p
                ga, gb = G[i, a], G[i, b]
                G[i, a] = c * ga - s * gb
                G[i, b] = s * ga + c * gb
            end
            for i in 1:q
                va, vb = V[i, a], V[i, b]
                V[i, a] = c * va - s * vb
                V[i, b] = s * va + c * vb
            end
        end
        rotated || (converged = true; break)
    end
    sv = T[finite ? column_norm(G, j) : T(NaN) for j in 1:q]
    perm = sortperm(sv; rev=true)
    S = T[jacobi_svd_unscale(sv[perm[j]], e) for j in 1:k]
    # the left vectors of G (normalized columns, completed to an orthonormal basis), the right
    # ones V; for Aᵀ they swap
    fulll, fullr = tall ? (fullu, fullv) : (fullv, fullu)
    L = zeros(T, p, fulll ? p : k)
    # (a column of subnormal elements is orthogonal to the others only to their precision:
    # its vector is completed as well, from its direction)
    done = falses(size(L, 2))
    for j in 1:k
        c = perm[j]
        sv[c] > 0 || continue
        L[:, j] .= view(G, :, c) ./ sv[c]
        done[j] = sv[c] >= 2 * floatmin(T)
        # (normalized again: the norm of a column of subnormal elements is rounded)
        done[j] || (L[:, j] ./= column_norm(L, j))
    end
    ncols = size(L, 2)
    # v orthogonal to the columns that are done (Gram-Schmidt, twice), and what is left of it
    function rest!(v::Vector{T})
        for _ in 1:2, r in 1:ncols
            done[r] || continue
            d = sum(i -> L[i, r] * v[i], 1:p)
            v .-= d .* view(L, :, r)
        end
        return sqrt(sum(abs2, v))
    end
    for j in 1:ncols
        done[j] && continue
        v = L[:, j]
        nv = rest!(v)
        if !(nv > T(0.5))
            # the unit vector farthest from the span of the columns done (one is not in it)
            far, at = -one(T), 1
            for i in 1:p
                d = one(T)
                for r in 1:ncols
                    done[r] && (d -= L[i, r]^2)
                end
                d > far && ((far, at) = (d, i))
            end
            fill!(v, zero(T)); v[at] = one(T)
            nv = rest!(v)
        end
        nv > 0 && (L[:, j] .= v ./ nv)
        done[j] = true
    end
    R = zeros(T, q, fullr ? q : k)
    for j in 1:size(R, 2)
        R[:, j] .= view(V, :, perm[j])
    end
    return tall ? (S, L, R, converged) : (S, R, L, converged)
end

# what a job character of `gesdd` and `gesvd` asks of the singular vectors of a side: none
# ('N'), the first min(m, n) ('S'), those written over A ('O') or all ('A'); `JOB_INVALID`
# for another character (in either case, as LAPACK's `lsame`)
const JOB_NONE, JOB_THIN, JOB_OVER, JOB_ALL, JOB_INVALID = 0, 1, 2, 3, -1
function svd_job(c::UInt8)
    c |= 0x20
    return c == UInt8('n') ? JOB_NONE : c == UInt8('s') ? JOB_THIN : c == UInt8('o') ? JOB_OVER :
           c == UInt8('a') ? JOB_ALL : JOB_INVALID
end

# the m×c matrix U into the array X (leading dimension ldx), and Vᵀ of the n×r V
function put_u!(X::ArrayArg{T}, ldx::Int, U::Matrix{T}) where {T}
    for j in 1:size(U, 2), i in 1:size(U, 1)
        setelem!(X, ldx, i, j, U[i, j])
    end
end
function put_vt!(X::ArrayArg{T}, ldx::Int, V::Matrix{T}) where {T}
    for j in 1:size(V, 1), i in 1:size(V, 2)
        setelem!(X, ldx, i, j, V[j, i])
    end
end

"""`gesdd`: the singular values (descending) of the m×n A and, by `jobz`, none of the
singular vectors ('N'), the first min(m, n) of each ('S', U m×k, Vᵀ k×n; 'O', the same with
A overwritten by U where m >= n, else by Vᵀ) or all ('A', U m×m, Vᵀ n×n). A is destroyed. A
workspace query where `lwork` is -1. `info` is -1 for another `jobz`, -4 where A has a NaN (as LAPACK's `gesdd`,
not its `gesvd`), 1 where the iteration did not converge."""
function gesdd!(jobz::UInt8, m::Int, n::Int, A::ArrayArg{T}, lda::Int, S::ArrayArg{T},
                U::ArrayArg{T}, ldu::Int, VT::ArrayArg{T}, ldvt::Int, work::ArrayArg{T},
                lwork::Int, iwork::ArrayArg{Int}, info) where {T}
    setinfo!(info, 0)
    jz = svd_job(jobz)
    jz == JOB_INVALID && (setinfo!(info, -1); return)
    if lwork == -1
        st!(work, 1, one(T))  # (no workspace is used)
        return
    end
    for j in 1:n, i in 1:m
        isnan(elem(A, lda, i, j)) && (setinfo!(info, -4); return)
    end
    sv, Uc, Vc, converged = jacobi_svd(m, n, A, lda, jz == JOB_ALL, jz == JOB_ALL)
    converged || setinfo!(info, 1)
    for j in eachindex(sv)
        st!(S, j, sv[j])
    end
    jz == JOB_NONE && return
    jz == JOB_OVER && m >= n ? put_u!(A, lda, Uc) : put_u!(U, ldu, Uc)
    jz == JOB_OVER && m < n ? put_vt!(A, lda, Vc) : put_vt!(VT, ldvt, Vc)
end

"""`gesvd`: as `gesdd`, the left and right singular vectors chosen separately (`jobu`,
`jobvt`): none ('N'), the first min(m, n) ('S', or 'O': written over A) or all ('A'). `info`
is -1 for another `jobu`, -2 for another `jobvt` or where both are 'O'."""
function gesvd!(jobu::UInt8, jobvt::UInt8, m::Int, n::Int, A::ArrayArg{T}, lda::Int,
                S::ArrayArg{T}, U::ArrayArg{T}, ldu::Int, VT::ArrayArg{T}, ldvt::Int,
                work::ArrayArg{T}, lwork::Int, info) where {T}
    setinfo!(info, 0)
    ju, jv = svd_job(jobu), svd_job(jobvt)
    ju == JOB_INVALID && (setinfo!(info, -1); return)
    (jv == JOB_INVALID || (ju == JOB_OVER && jv == JOB_OVER)) && (setinfo!(info, -2); return)
    if lwork == -1
        st!(work, 1, one(T))  # (no workspace is used)
        return
    end
    sv, Uc, Vc, converged = jacobi_svd(m, n, A, lda, ju == JOB_ALL, jv == JOB_ALL)
    converged || setinfo!(info, 1)
    for j in eachindex(sv)
        st!(S, j, sv[j])
    end
    ju == JOB_OVER ? put_u!(A, lda, Uc) : ju != JOB_NONE && put_u!(U, ldu, Uc)
    jv == JOB_OVER ? put_vt!(A, lda, Vc) : jv != JOB_NONE && put_vt!(VT, ldvt, Vc)
end


## symmetric indefinite: A = U D Uᵀ or L D Lᵀ, D of 1×1 and 2×2 blocks (Bunch-Kaufman, LAPACK's
## unblocked `dsytf2` and `dsytf2_rook`, and their solves)

# the first of the n elements of largest magnitude from A(i, j) in steps (di, dj) (`idamax`)
function iamax_at(A::ArrayArg{T}, lda::Int, n::Int, i::Int, j::Int, di::Int, dj::Int) where {T}
    n < 1 && return 0
    k, m = 1, abs(elem(A, lda, i, j))
    for t in 2:n
        a = abs(elem(A, lda, i + (t - 1) * di, j + (t - 1) * dj))
        a > m && ((k, m) = (t, a))
    end
    return k
end

# swap the n elements from A(i1, j1) in steps (a1, b1) with those from A(i2, j2) (`dswap`)
function swap_at!(A, lda::Int, n::Int, i1::Int, j1::Int, a1::Int, b1::Int, i2::Int, j2::Int, a2::Int, b2::Int)
    for t in 0:n-1
        x = elem(A, lda, i1 + t * a1, j1 + t * b1)
        setelem!(A, lda, i1 + t * a1, j1 + t * b1, elem(A, lda, i2 + t * a2, j2 + t * b2))
        setelem!(A, lda, i2 + t * a2, j2 + t * b2, x)
    end
end
swap_diag!(A, lda::Int, p::Int, q::Int) =
    (x = elem(A, lda, p, p); setelem!(A, lda, p, p, elem(A, lda, q, q)); setelem!(A, lda, q, q, x))

# the symmetric rank-1 update of the n×n block from A(o+1, o+1), in its `upper` triangle or
# the lower one, with the n elements of the column `c` of A from row `r` (`dsyr`)
function syr_at!(A::ArrayArg{T}, lda::Int, upper::Bool, n::Int, alpha::T, r::Int, c::Int, o::Int) where {T}
    for j in 1:n
        xj = elem(A, lda, r + j - 1, c)
        xj == 0 && continue
        t = alpha * xj
        for i in (upper ? (1:j) : (j:n))
            setelem!(A, lda, o + i, o + j, elem(A, lda, o + i, o + j) + elem(A, lda, r + i - 1, c) * t)
        end
    end
end

"""`sytf2`/`sytf2_rook`: the factorization of `sytrf` (Bunch-Kaufman's partial pivoting) or
`sytrf_rook` (rook pivoting), unblocked; `info` > 0 at the first zero pivot."""
function sytf2!(uplo::UInt8, n::Int, A::ArrayArg{T}, lda::Int, ipiv::ArrayArg{Int}, info, rook::Bool) where {T}
    alpha = (one(T) + sqrt(T(17))) / 8
    sfmin = floatmin(T)
    inf = 0
    upper = isupper(uplo)
    k = upper ? n : 1
    while upper ? k >= 1 : k <= n
        kstep = 1
        p = k
        absakk = abs(elem(A, lda, k, k))
        if upper
            imax = k > 1 ? iamax_at(A, lda, k - 1, 1, k, 1, 0) : 0
        else
            imax = k < n ? k + iamax_at(A, lda, n - k, k + 1, k, 1, 0) : 0
        end
        colmax = imax > 0 ? abs(elem(A, lda, imax, k)) : zero(T)
        if max(absakk, colmax) == 0 || (!rook && isnan(absakk))
            inf == 0 && (inf = k)
            kp = k
        else
            if !(absakk < alpha * colmax)
                kp = k
            elseif !rook
                # the largest off-diagonal element of the row and column imax
                if upper
                    jmax = imax + iamax_at(A, lda, k - imax, imax, imax + 1, 0, 1)
                    rowmax = abs(elem(A, lda, imax, jmax))
                    if imax > 1
                        jmax = iamax_at(A, lda, imax - 1, 1, imax, 1, 0)
                        rowmax = max(rowmax, abs(elem(A, lda, jmax, imax)))
                    end
                else
                    jmax = k - 1 + iamax_at(A, lda, imax - k, imax, k, 0, 1)
                    rowmax = abs(elem(A, lda, imax, jmax))
                    if imax < n
                        jmax = imax + iamax_at(A, lda, n - imax, imax + 1, imax, 1, 0)
                        rowmax = max(rowmax, abs(elem(A, lda, jmax, imax)))
                    end
                end
                if absakk >= alpha * colmax * (colmax / rowmax)
                    kp = k
                elseif abs(elem(A, lda, imax, imax)) >= alpha * rowmax
                    kp = imax
                else
                    kp = imax
                    kstep = 2
                end
            else
                # rook: along rows and columns until a pivot (or a 2×2 one) is found
                while true
                    if upper
                        if imax != k
                            jmax = imax + iamax_at(A, lda, k - imax, imax, imax + 1, 0, 1)
                            rowmax = abs(elem(A, lda, imax, jmax))
                        else
                            rowmax = zero(T)
                        end
                        if imax > 1
                            itemp = iamax_at(A, lda, imax - 1, 1, imax, 1, 0)
                            dtemp = abs(elem(A, lda, itemp, imax))
                            dtemp > rowmax && ((rowmax, jmax) = (dtemp, itemp))
                        end
                    else
                        if imax != k
                            jmax = k - 1 + iamax_at(A, lda, imax - k, imax, k, 0, 1)
                            rowmax = abs(elem(A, lda, imax, jmax))
                        else
                            rowmax = zero(T)
                        end
                        if imax < n
                            itemp = imax + iamax_at(A, lda, n - imax, imax + 1, imax, 1, 0)
                            dtemp = abs(elem(A, lda, itemp, imax))
                            dtemp > rowmax && ((rowmax, jmax) = (dtemp, itemp))
                        end
                    end
                    if !(abs(elem(A, lda, imax, imax)) < alpha * rowmax)
                        kp = imax
                        break
                    elseif p == jmax || rowmax <= colmax
                        kp = imax
                        kstep = 2
                        break
                    else
                        p = imax
                        colmax = rowmax
                        imax = jmax
                    end
                end
            end
            kk = upper ? k - kstep + 1 : k + kstep - 1
            if rook && kstep == 2 && p != k
                if upper
                    p > 1 && swap_at!(A, lda, p - 1, 1, k, 1, 0, 1, p, 1, 0)
                    p < k - 1 && swap_at!(A, lda, k - p - 1, p + 1, k, 1, 0, p, p + 1, 0, 1)
                else
                    p < n && swap_at!(A, lda, n - p, p + 1, k, 1, 0, p + 1, p, 1, 0)
                    p > k + 1 && swap_at!(A, lda, p - k - 1, k + 1, k, 1, 0, p, k + 1, 0, 1)
                end
                swap_diag!(A, lda, k, p)
            end
            if kp != kk
                # interchange rows and columns kk and kp of the trailing (or leading) block
                if upper
                    kp > 1 && swap_at!(A, lda, kp - 1, 1, kk, 1, 0, 1, kp, 1, 0)
                    kk - kp - 1 > 0 && swap_at!(A, lda, kk - kp - 1, kp + 1, kk, 1, 0, kp, kp + 1, 0, 1)
                else
                    kp < n && swap_at!(A, lda, n - kp, kp + 1, kk, 1, 0, kp + 1, kp, 1, 0)
                    kp - kk - 1 > 0 && swap_at!(A, lda, kp - kk - 1, kk + 1, kk, 1, 0, kp, kk + 1, 0, 1)
                end
                swap_diag!(A, lda, kk, kp)
                if kstep == 2
                    r = upper ? k - 1 : k + 1
                    x = elem(A, lda, r, k)
                    setelem!(A, lda, r, k, elem(A, lda, kp, k))
                    setelem!(A, lda, kp, k, x)
                end
            end
            if kstep == 1
                # A := A - (1/d) x xᵀ on the rest, x the column k (scaled by 1/d after)
                m, r, o = upper ? (k - 1, 1, 0) : (n - k, k + 1, k)
                if m > 0
                    akk = elem(A, lda, k, k)
                    if !rook || abs(akk) >= sfmin
                        d = one(T) / akk
                        syr_at!(A, lda, upper, m, -d, r, k, o)
                        for i in r:r+m-1
                            setelem!(A, lda, i, k, d * elem(A, lda, i, k))
                        end
                    else
                        for i in r:r+m-1
                            setelem!(A, lda, i, k, elem(A, lda, i, k) / akk)
                        end
                        syr_at!(A, lda, upper, m, -akk, r, k, o)
                    end
                end
            elseif upper && k > 2
                # A := A - (W(k-1) W(k)) D⁻¹ (W(k-1) W(k))ᵀ on A(1:k-2, 1:k-2)
                d12 = elem(A, lda, k - 1, k)
                d22 = elem(A, lda, k - 1, k - 1) / d12
                d11 = elem(A, lda, k, k) / d12
                t = one(T) / (d11 * d22 - one(T))
                rook || (d12 = t / d12)
                for j in k-2:-1:1
                    a1, a0 = elem(A, lda, j, k - 1), elem(A, lda, j, k)
                    wkm1 = (rook ? t : d12) * (d11 * a1 - a0)
                    wk = (rook ? t : d12) * (d22 * a0 - a1)
                    for i in j:-1:1
                        v = rook ? elem(A, lda, i, j) - (elem(A, lda, i, k) / d12) * wk - (elem(A, lda, i, k - 1) / d12) * wkm1 :
                                   elem(A, lda, i, j) - elem(A, lda, i, k) * wk - elem(A, lda, i, k - 1) * wkm1
                        setelem!(A, lda, i, j, v)
                    end
                    setelem!(A, lda, j, k, rook ? wk / d12 : wk)
                    setelem!(A, lda, j, k - 1, rook ? wkm1 / d12 : wkm1)
                end
            elseif !upper && k < n - 1
                d21 = elem(A, lda, k + 1, k)
                d11 = elem(A, lda, k + 1, k + 1) / d21
                d22 = elem(A, lda, k, k) / d21
                t = one(T) / (d11 * d22 - one(T))
                rook || (d21 = t / d21)
                for j in k+2:n
                    a0, a1 = elem(A, lda, j, k), elem(A, lda, j, k + 1)
                    wk = (rook ? t : d21) * (d11 * a0 - a1)
                    wkp1 = (rook ? t : d21) * (d22 * a1 - a0)
                    for i in j:n
                        v = rook ? elem(A, lda, i, j) - (elem(A, lda, i, k) / d21) * wk - (elem(A, lda, i, k + 1) / d21) * wkp1 :
                                   elem(A, lda, i, j) - elem(A, lda, i, k) * wk - elem(A, lda, i, k + 1) * wkp1
                        setelem!(A, lda, i, j, v)
                    end
                    setelem!(A, lda, j, k, rook ? wk / d21 : wk)
                    setelem!(A, lda, j, k + 1, rook ? wkp1 / d21 : wkp1)
                end
            end
        end
        # the interchanges: kp of a 1×1 block; of a 2×2 one, -kp on both (Bunch-Kaufman) or
        # the two of rook pivoting
        if kstep == 1
            st!(ipiv, k, kp)
        else
            st!(ipiv, k, rook ? -p : -kp)
            st!(ipiv, upper ? k - 1 : k + 1, -kp)
        end
        k = upper ? k - kstep : k + kstep
    end
    setinfo!(info, inf)
end

"`sytrf` (`rook` false) and `sytrf_rook`: unblocked (a workspace query where `lwork` is -1)."
function sytrf!(uplo::UInt8, n::Int, A::ArrayArg{T}, lda::Int, ipiv::ArrayArg{Int},
                work::ArrayArg{T}, lwork::Int, info, rook::Bool=false) where {T}
    if lwork == -1
        st!(work, 1, T(max(1, n)))
        setinfo!(info, 0)
        return
    end
    sytf2!(uplo, n, A, lda, ipiv, info, rook)
end
sytrf_rook!(uplo::UInt8, n::Int, A::ArrayArg{T}, lda::Int, ipiv::ArrayArg{Int},
            work::ArrayArg{T}, lwork::Int, info) where {T} = sytrf!(uplo, n, A, lda, ipiv, work, lwork, info, true)

swaprhs!(B, ldb::Int, p::Int, q::Int, nrhs::Int) = p == q || swaprows!(B, ldb, p, q, nrhs)

# B(rows r .+ (0:m-1), :) -= A(r:r+m-1, c) * B(k, :)  (`dger`)
function ger_rhs!(B::ArrayArg{T}, ldb::Int, A::ArrayArg{T}, lda::Int, m::Int, r::Int, c::Int, k::Int, nrhs::Int) where {T}
    for j in 1:nrhs
        t = -elem(B, ldb, k, j)
        for i in 0:m-1
            setelem!(B, ldb, r + i, j, elem(B, ldb, r + i, j) + elem(A, lda, r + i, c) * t)
        end
    end
end
# B(k, :) -= A(r:r+m-1, c)ᵀ B(r:r+m-1, :)  (`dgemv` of Bᵀ)
function gemv_rhs!(B::ArrayArg{T}, ldb::Int, A::ArrayArg{T}, lda::Int, m::Int, r::Int, c::Int, k::Int, nrhs::Int) where {T}
    for j in 1:nrhs
        t = zero(T)
        for i in 0:m-1
            t += elem(B, ldb, r + i, j) * elem(A, lda, r + i, c)
        end
        setelem!(B, ldb, k, j, elem(B, ldb, k, j) - t)
    end
end
# the 2×2 block of D at rows (a, b), its off-diagonal element A(a, b) of the stored triangle
function solve2!(B::ArrayArg{T}, ldb::Int, A::ArrayArg{T}, lda::Int, a::Int, b::Int, offd::T, nrhs::Int) where {T}
    akm1 = elem(A, lda, a, a) / offd
    ak = elem(A, lda, b, b) / offd
    denom = akm1 * ak - one(T)
    for j in 1:nrhs
        bkm1 = elem(B, ldb, a, j) / offd
        bk = elem(B, ldb, b, j) / offd
        setelem!(B, ldb, a, j, (ak * bkm1 - bk) / denom)
        setelem!(B, ldb, b, j, (akm1 * bk - bkm1) / denom)
    end
end

"""`sytrs` (`rook` false) and `sytrs_rook`: solve A X = B with the factors of `sytrf` (or
`sytrf_rook`), X overwriting B."""
function sytrs!(uplo::UInt8, n::Int, nrhs::Int, A::ArrayArg{T}, lda::Int, ipiv::ArrayArg{Int},
                B::ArrayArg{T}, ldb::Int, info, rook::Bool=false) where {T}
    setinfo!(info, 0)
    if isupper(uplo)
        # U D X = B, then Uᵀ X = B
        k = n
        while k >= 1
            if ld(ipiv, k) > 0
                swaprhs!(B, ldb, k, ld(ipiv, k), nrhs)
                ger_rhs!(B, ldb, A, lda, k - 1, 1, k, k, nrhs)
                d = one(T) / elem(A, lda, k, k)
                for j in 1:nrhs
                    setelem!(B, ldb, k, j, d * elem(B, ldb, k, j))
                end
                k -= 1
            else
                swaprhs!(B, ldb, rook ? k : k - 1, -ld(ipiv, k), nrhs)
                rook && swaprhs!(B, ldb, k - 1, -ld(ipiv, k - 1), nrhs)
                ger_rhs!(B, ldb, A, lda, k - 2, 1, k, k, nrhs)
                ger_rhs!(B, ldb, A, lda, k - 2, 1, k - 1, k - 1, nrhs)
                solve2!(B, ldb, A, lda, k - 1, k, elem(A, lda, k - 1, k), nrhs)
                k -= 2
            end
        end
        k = 1
        while k <= n
            if ld(ipiv, k) > 0
                gemv_rhs!(B, ldb, A, lda, k - 1, 1, k, k, nrhs)
                swaprhs!(B, ldb, k, ld(ipiv, k), nrhs)
                k += 1
            else
                gemv_rhs!(B, ldb, A, lda, k - 1, 1, k, k, nrhs)
                gemv_rhs!(B, ldb, A, lda, k - 1, 1, k + 1, k + 1, nrhs)
                swaprhs!(B, ldb, k, -ld(ipiv, k), nrhs)
                rook && swaprhs!(B, ldb, k + 1, -ld(ipiv, k + 1), nrhs)
                k += 2
            end
        end
    else
        # L D X = B, then Lᵀ X = B
        k = 1
        while k <= n
            if ld(ipiv, k) > 0
                swaprhs!(B, ldb, k, ld(ipiv, k), nrhs)
                ger_rhs!(B, ldb, A, lda, n - k, k + 1, k, k, nrhs)
                d = one(T) / elem(A, lda, k, k)
                for j in 1:nrhs
                    setelem!(B, ldb, k, j, d * elem(B, ldb, k, j))
                end
                k += 1
            else
                swaprhs!(B, ldb, rook ? k : k + 1, -ld(ipiv, k), nrhs)
                rook && swaprhs!(B, ldb, k + 1, -ld(ipiv, k + 1), nrhs)
                ger_rhs!(B, ldb, A, lda, n - k - 1, k + 2, k, k, nrhs)
                ger_rhs!(B, ldb, A, lda, n - k - 1, k + 2, k + 1, k + 1, nrhs)
                solve2!(B, ldb, A, lda, k, k + 1, elem(A, lda, k + 1, k), nrhs)
                k += 2
            end
        end
        k = n
        while k >= 1
            if ld(ipiv, k) > 0
                gemv_rhs!(B, ldb, A, lda, n - k, k + 1, k, k, nrhs)
                swaprhs!(B, ldb, k, ld(ipiv, k), nrhs)
                k -= 1
            else
                gemv_rhs!(B, ldb, A, lda, n - k, k + 1, k, k, nrhs)
                gemv_rhs!(B, ldb, A, lda, n - k, k + 1, k - 1, k - 1, nrhs)
                swaprhs!(B, ldb, k, -ld(ipiv, k), nrhs)
                rook && swaprhs!(B, ldb, k - 1, -ld(ipiv, k - 1), nrhs)
                k -= 2
            end
        end
    end
end
sytrs_rook!(uplo::UInt8, n::Int, nrhs::Int, A::ArrayArg{T}, lda::Int, ipiv::ArrayArg{Int},
            B::ArrayArg{T}, ldb::Int, info) where {T} = sytrs!(uplo, n, nrhs, A, lda, ipiv, B, ldb, info, true)

end

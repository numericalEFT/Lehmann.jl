# QR of [αI; A] without storing dense padding or forming A'A. Keep only
# the lower part of thin Q, and store R in upper triangular column panels.
using LinearAlgebra.BLAS: @blasfunc
using LinearAlgebra: BlasInt
struct _ExpQR
    Q::Matrix{Float64}
    panels::Vector{Matrix{Float64}}
end

function _exp_qr!(A::Matrix{Float64}, α::Float64)
    m,n = size(A)
    m>0 && n>0 && isfinite(α) && α>0 || throw(ArgumentError("expected nonempty design and positive ridge"))
    R = zeros(n,n)
    R[diagind(R)] .= α
    nb = min(n,64)
    T = Matrix{Float64}(undef,nb,n)
    work = Vector{Float64}(undef,nb*n)
    info = Ref{BlasInt}(0)
    # DTPQRT with L=0 handles the triangular and rectangular blocks.
    ccall((@blasfunc(dtpqrt_), LinearAlgebra.LAPACK.liblapack), Cvoid,
          (Ref{BlasInt}, Ref{BlasInt}, Ref{BlasInt}, Ref{BlasInt},
           Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt},
           Ptr{Float64}, Ref{BlasInt}), m,n,0,nb,R,n,A,m,T,nb,work,info)
    iszero(info[]) || error("LAPACK DTPQRT returned $(info[])")

    # The reflectors have columns [I; V] with V stored in A. In compact
    # WY form Qbottom = -V/W where W+W' = I+V'V and W is upper triangular.
    # Borrow the unused lower triangle of R for W'. Do not form α/R-I,
    # which loses weak modes. A skipped reflector has a zero column in V.
    diagonal = diag(R)
    BLAS.syrk!('L','T',1.0,A,0.0,R)
    for j=1:n
        R[j,j] = 0.5*(1+R[j,j])
    end
    BLAS.trsm!('R','L','T','N',-1.0,R,A)
    R[diagind(R)] .= diagonal
    panels = [R[1:min(i+127,n),i:min(i+127,n)] for i in 1:128:n]
    _ExpQR(A,panels)
end

# In-place R \ X or R' \ X, with BLAS on the rectangular parts of panels.
function _exp_tri!(f::_ExpQR,X,adj=false)
    for i in (adj ? eachindex(f.panels) : reverse(eachindex(f.panels)))
        P = f.panels[i]
        k = size(P,1)-size(P,2)
        @views begin
            U = UpperTriangular(P[k+1:end,:])
            Y = X[k+1:size(P,1),:]
            Z = X[1:k,:]
            H = P[1:k,:]
            if adj
                k>0 && mul!(Y,transpose(H),Z,-1.0,1.0)
                ldiv!(transpose(U),Y)
            else
                ldiv!(U,Y)
                k>0 && mul!(Z,H,Y,-1.0,1.0)
            end
        end
    end
    X
end

_exp_qr_solve(f,Y) = _exp_tri!(f,transpose(f.Q)*Y)
_exp_qr_adjoint(f,K) = f.Q*_exp_tri!(f,K,true)

function _exp_qr_apply(f,C)
    for P in f.panels
        k = size(P,1)-size(P,2)
        @views begin
            Y = C[k+1:size(P,1),:]
            k>0 && mul!(C[1:k,:],P[1:k,:],Y,1.0,1.0)
            lmul!(UpperTriangular(P[k+1:end,:]),Y)
        end
    end
    f.Q*C
end

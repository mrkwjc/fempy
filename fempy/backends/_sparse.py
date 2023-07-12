from fempy.backends import np


# Wrap umfpack direct solver
try:
    from scikits import umfpack

    if np.cupy is None:
        usplu = umfpack.splu
    else:

        class usplu:
            def __init__(self, A, **kwargs):
                umfpack.assumeSortedIndices = A.has_sorted_indices
                self.umfpack = umfpack
                A = A.get()
                # Needed for large matrices
                A.indptr = A.indptr.astype(int)
                A.indices = A.indices.astype(int)
                self._LU = umfpack.splu(A, **kwargs)

            def solve(self, b):
                return np.asarray(self._LU.solve(np.asnumpy(b)))

            @property
            def L(self):
                raise NotImplementedError

            @property
            def U(self):
                raise NotImplementedError

except ImportError:
    usplu = None


# Wrap pypardiso direct solver
try:
    import pypardiso

    if np.cupy is None:
        class psplu:
            def __init__(self, A, **kwargs):
                self.A = A

            def solve(self, b):
                # this works on default pypardiso.PyPardisoSolver, A is
                # factorized, so recalling spsolve with the same A is fast
                x = pypardiso.spsolve(self.A, b, factorize=True)
                return x
    else:
        class psplu:
            def __init__(self, A, **kwargs):
                self.A = A.get()

            def solve(self, b):
                # this works on default pypardiso.PyPardisoSolver, A is
                # factorized, so recalling spsolve with the same A is fast
                x = pypardiso.spsolve(self.A, np.asnumpy(b), factorize=True)
                return np.asarray(x)

except ImportError:
    psplu = None


# Add bicgstab solver which is not yet in cupyx (taken from pyamg project)
def bicgstab(A, b, x0=None, tol=1e-8, maxiter=None, xtype=None, M=None,
             callback=None, residuals=None, atol=1e-8):
    """Biconjugate Gradient Algorithm with Stabilization.

    Solves the linear system Ax = b. Left preconditioning is supported.

    Parameters
    ----------
    A : array, matrix, sparse matrix, LinearOperator
        n x n, linear system to solve
    b : array, matrix
        right hand side, shape is (n,) or (n,1)
    x0 : array, matrix
        initial guess, default is a vector of zeros
    tol : float
        relative convergence tolerance, i.e. tol is scaled by ||r_0||_2
    maxiter : int
        maximum number of allowed iterations
    xtype : type
        dtype for the solution, default is automatic type detection
    M : array, matrix, sparse matrix, LinearOperator
        n x n, inverted preconditioner, i.e. solve M A A.H x = M b.
    callback : function
        User-supplied function is called after each iteration as
        callback(xk), where xk is the current solution vector
    residuals : list
        residuals has the residual norm history,
        including the initial residual, appended to it

    Returns
    -------
    (xNew, info)
    xNew : an updated guess to the solution of Ax = b
    info : halting status of bicgstab

            ==  ======================================
            0   successful exit
            >0  convergence to tolerance not achieved,
                return iteration count instead.
            <0  numerical breakdown, or illegal input
            ==  ======================================

    Notes
    -----
    The LinearOperator class is in scipy.sparse.linalg.interface.
    Use this class if you prefer to define A or M as a mat-vec routine
    as opposed to explicitly constructing the matrix.  A.psolve(..) is
    still supported as a legacy.

    Examples
    --------
    >>> from pyamg.krylov.bicgstab import bicgstab
    >>> from pyamg.util.linalg import norm
    >>> import numpy as np
    >>> from pyamg.gallery import poisson
    >>> A = poisson((10,10))
    >>> b = np.ones((A.shape[0],))
    >>> (x,flag) = bicgstab(A,b, maxiter=2, tol=1e-8)
    >>> print norm(b - A*x)
    4.68163045309

    References
    ----------
    .. [1] Yousef Saad, "Iterative Methods for Sparse Linear Systems,
       Second Edition", SIAM, pp. 231-234, 2003
       http://www-users.cs.umn.edu/~saad/books.html

    """
    # Convert inputs to linear system, with error checking
    # _make_system = np.cupyx.scipy.sparse.linalg._iterative._make_system
    from cupyx.scipy.sparse.linalg._iterative import _make_system
    A, M, x, b = _make_system(A, M, x0, b)

    # Ensure that warnings are always reissued from this function
    # import warnings
    # warnings.filterwarnings('always', module='pyamg.krylov._bicgstab')

    # Check iteration numbers
    if maxiter is None:
        maxiter = len(x) + 5
    elif maxiter < 1:
        raise ValueError('Number of iterations must be positive')

    # Prep for method
    r = b - A*x
    normr = np.linalg.norm(r)

    if residuals is not None:
        residuals[:] = [normr]

    # Check initial guess ( scaling by b, if b != 0,
    #   must account for case when norm(b) is very small)
    normb = np.linalg.norm(b)
    if normb == 0.0:
        normb = 1.0
    if normr < tol*normb:
        return x, 0

    # Scale tol by ||r_0||_2
    if normr != 0.0:
        tol = tol*normr

    # Is this a one dimensional matrix?
    if A.shape[0] == 1:
        entry = np.ravel(A*np.array([1.0], dtype=xtype))
        return b/entry, 0  # (postprocess(b/entry), 0)

    rstar = r.copy()
    p = r.copy()

    rrstarOld = np.inner(rstar.conjugate(), r)

    iters = 0

    # Begin BiCGStab
    while True:
        Mp = M*p
        AMp = A*Mp

        # alpha = (r_j, rstar) / (A*M*p_j, rstar)
        alpha = rrstarOld/np.inner(rstar.conjugate(), AMp)

        # s_j = r_j - alpha*A*M*p_j
        s = r - alpha*AMp
        Ms = M*s
        AMs = A*Ms

        # omega = (A*M*s_j, s_j)/(A*M*s_j, A*M*s_j)
        omega = np.inner(AMs.conjugate(), s)/np.inner(AMs.conjugate(), AMs)

        # x_{j+1} = x_j +  alpha*M*p_j + omega*M*s_j
        x = x + alpha*Mp + omega*Ms

        # r_{j+1} = s_j - omega*A*M*s
        r = s - omega*AMs

        # beta_j = (r_{j+1}, rstar)/(r_j, rstar) * (alpha/omega)
        rrstarNew = np.inner(rstar.conjugate(), r)
        beta = (rrstarNew / rrstarOld) * (alpha / omega)
        rrstarOld = rrstarNew

        # p_{j+1} = r_{j+1} + beta*(p_j - omega*A*M*p)
        p = r + beta*(p - omega*AMp)

        iters += 1

        normr = np.linalg.norm(r)

        if residuals is not None:
            residuals.append(normr)

        if callback is not None:
            callback(x)

        if normr < tol:
            return x, 0

        if iters == maxiter:
            return x, iters


if __name__ == '__main__':
    import cupyx
    n = 500
    A = cupyx.scipy.sparse.rand(n, n, density=0.2)
    A = A+A.transpose() + cupyx.scipy.sparse.eye(n) * 100
    b = np.random.rand(n)
    x0 = np.random.rand(n)
    x = bicgstab(A, b, x0)[0]
    np.testing.assert_array_almost_equal(A.dot(x), b)

    iD = 1./A.diagonal()
    from fempy.backends import sparse
    def matvec(b):
        return iD*b
    M = sparse.linalg.LinearOperator(A.shape, matvec=matvec)
    x = bicgstab(A, b, x0, M=M)[0]
    np.testing.assert_array_almost_equal(A.dot(x), b)

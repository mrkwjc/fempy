# ### Interface to cusparseDcsrilu02 and cusparseDcsrsv2 functions

# from __future__ import print_function
# import numpy as np
# import scipy.sparse as sp
import sys
import platform
import ctypes
import cupy, cupyx  # >=8.0.0rc1
import math


######### This code is based on skcuda/cusparse.py

# Load library:
_linux_version_list = [11.0, 10.1, 10.0, 9.2, 9.1, 9.0, 8.0, 7.5,
                       7.0, 6.5, 6.0, 5.5, 5.0, 4.0]
_win32_version_list = [110, 10, 10, 100, 92, 91, 90, 80, 75,
                       70, 65, 60, 55, 50, 40]
if 'linux' in sys.platform:
    _libcusparse_libname_list = ['libcusparse.so'] + \
                                ['libcusparse.so.%s' % v
                                 for v in _linux_version_list]
elif sys.platform == 'darwin':
    _libcusparse_libname_list = ['libcusparse.dylib']
elif sys.platform == 'win32':
    if platform.machine().endswith('64'):
        _libcusparse_libname_list = ['cusparse.dll'] + \
            ['cusparse64_%s.dll' % v for v in _win32_version_list]
    else:
        _libcusparse_libname_list = ['cusparse.dll'] + \
            ['cusparse32_%s.dll' % v for v in _win32_version_list]
else:
    raise RuntimeError('unsupported platform')

# Print understandable error message when library cannot be found:
_libcusparse = None
for _libcusparse_libname in _libcusparse_libname_list:
    try:
        if sys.platform == 'win32':
            _libcusparse = ctypes.windll.LoadLibrary(_libcusparse_libname)
        else:
            _libcusparse = ctypes.cdll.LoadLibrary(_libcusparse_libname)
    except OSError:
        pass
    else:
        break
if _libcusparse is None:
    OSError('CUDA sparse library not found')


# Define exceptions
class cusparseError(Exception):
    """CUSPARSE error"""
    pass

class cusparseStatusNotInitialized(cusparseError):
    """CUSPARSE library not initialized"""
    pass

class cusparseStatusAllocFailed(cusparseError):
    """CUSPARSE resource allocation failed"""
    pass

class cusparseStatusInvalidValue(cusparseError):
    """Unsupported value passed to the function"""
    pass

class cusparseStatusArchMismatch(cusparseError):
    """Function requires a feature absent from the device architecture"""
    pass

class cusparseStatusMappingError(cusparseError):
    """An access to GPU memory space failed"""
    pass

class cusparseStatusExecutionFailed(cusparseError):
    """GPU program failed to execute"""
    pass

class cusparseStatusInternalError(cusparseError):
    """An internal CUSPARSE operation failed"""
    pass

class cusparseStatusMatrixTypeNotSupported(cusparseError):
    """The matrix type is not supported by this function"""
    pass

cusparseExceptions = {
    1: cusparseStatusNotInitialized,
    2: cusparseStatusAllocFailed,
    3: cusparseStatusInvalidValue,
    4: cusparseStatusArchMismatch,
    5: cusparseStatusMappingError,
    6: cusparseStatusExecutionFailed,
    7: cusparseStatusInternalError,
    8: cusparseStatusMatrixTypeNotSupported,
    }

def cusparseCheckStatus(status):
    """
    Raise CUSPARSE exception
    Raise an exception corresponding to the specified CUSPARSE error
    code.
    Parameters
    ----------
    status : int
        CUSPARSE error code.
    See Also
    --------
    cusparseExceptions
    """
    if status != 0:
        try:
            raise cusparseExceptions[status]
        except KeyError:
            raise cusparseError


## Define constants

# Matrix types:
CUSPARSE_MATRIX_TYPE_GENERAL = 0
CUSPARSE_MATRIX_TYPE_SYMMETRIC = 1
CUSPARSE_MATRIX_TYPE_HERMITIAN = 2
CUSPARSE_MATRIX_TYPE_TRIANGULAR = 3

CUSPARSE_FILL_MODE_LOWER = 0
CUSPARSE_FILL_MODE_UPPER = 1

# Whether or not a matrix' diagonal entries are unity:
CUSPARSE_DIAG_TYPE_NON_UNIT = 0
CUSPARSE_DIAG_TYPE_UNIT = 1

# Matrix index bases:
CUSPARSE_INDEX_BASE_ZERO = 0
CUSPARSE_INDEX_BASE_ONE = 1

# Operation types:
CUSPARSE_OPERATION_NON_TRANSPOSE = 0
CUSPARSE_OPERATION_TRANSPOSE = 1
CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE = 2

# Whether or not to parse elements of a dense matrix row or column-wise.
CUSPARSE_DIRECTION_ROW = 0
CUSPARSE_DIRECTION_COLUMN = 1

# Solve policy
CUSPARSE_SOLVE_POLICY_NO_LEVEL = 0
CUSPARSE_SOLVE_POLICY_USE_LEVEL = 1


#####################################################################
# cuSparse routines definitions
_libcusparse.cusparseCreate.restype = int
_libcusparse.cusparseCreate.argtypes = [ctypes.c_void_p]
def cusparseCreate():
    """
    Initialize CUSPARSE.

    Initializes CUSPARSE and creates a handle to a structure holding
    the CUSPARSE library context.

    Returns
    -------
    handle : int
        CUSPARSE library context.
    """
    handle = ctypes.c_void_p()
    status = _libcusparse.cusparseCreate(ctypes.byref(handle))
    cusparseCheckStatus(status)
    return handle.value


_libcusparse.cusparseDestroy.restype = int
_libcusparse.cusparseDestroy.argtypes = [ctypes.c_int]
def cusparseDestroy(handle):
    """
    Release CUSPARSE resources.
    Releases hardware resources used by CUSPARSE
    Parameters
    ----------
    handle : int
        CUSPARSE library context.
    """
    status = _libcusparse.cusparseDestroy(handle)
    cusparseCheckStatus(status)


_libcusparse.cusparseCreateMatDescr.restype = int
_libcusparse.cusparseCreateMatDescr.argtypes = [ctypes.c_void_p]
def cusparseCreateMatDescr():
    """
    Initialize a sparse matrix descriptor.
    Initializes the `MatrixType` and `IndexBase` fields of the matrix
    descriptor to the default values `CUSPARSE_MATRIX_TYPE_GENERAL`
    and `CUSPARSE_INDEX_BASE_ZERO`.
    Returns
    -------
    desc : cusparseMatDescr
        Matrix descriptor.
    """
    descr = ctypes.c_void_p()
    status = _libcusparse.cusparseCreateMatDescr(ctypes.byref(descr))
    cusparseCheckStatus(status)
    return descr


_libcusparse.cusparseSetMatType.restype = int
_libcusparse.cusparseSetMatType.argtypes = [ctypes.c_void_p,
                                            ctypes.c_int]
def cusparseSetMatType(desc, type):
    """
    Sets the matrix type of the specified matrix.
    Parameters
    ----------
    desc : cusparseMatDescr
        Matrix descriptor.
    type : int
        Matrix type.
    """

    status = _libcusparse.cusparseSetMatType(desc, type)
    cusparseCheckStatus(status)


_libcusparse.cusparseSetMatFillMode.restype = int
_libcusparse.cusparseSetMatFillMode.argtypes = [ctypes.c_void_p,
                                                ctypes.c_int]
def cusparseSetMatFillMode(desc, type):
    """
    Sets the matrix type of the specified matrix.
    Parameters
    ----------
    desc : cusparseMatDescr
        Matrix descriptor.
    type : int
        Matrix type.
    """
    status = _libcusparse.cusparseSetMatFillMode(desc, type)
    cusparseCheckStatus(status)


_libcusparse.cusparseSetMatDiagType.restype = int
_libcusparse.cusparseSetMatDiagType.argtypes = [ctypes.c_void_p,
                                                ctypes.c_int]
def cusparseSetMatDiagType(desc, type):
    """
    Sets the matrix type of the specified matrix.
    Parameters
    ----------
    desc : cusparseMatDescr
        Matrix descriptor.
    type : int
        Matrix type.
    """
    status = _libcusparse.cusparseSetMatDiagType(desc, type)
    cusparseCheckStatus(status)


_libcusparse.cusparseCreateCsrilu02Info.restype = int
_libcusparse.cusparseCreateCsrilu02Info.argtypes = [ctypes.c_void_p]
def cusparseCreateCsrilu02Info():
    """
    Create Csrilu02Info object (ilu0 decomposition info)
    """
    info = ctypes.c_void_p()
    status = _libcusparse.cusparseCreateCsrilu02Info(ctypes.byref(info))
    cusparseCheckStatus(status)
    return info


_libcusparse.cusparseCreateCsrsv2Info.restype = int
_libcusparse.cusparseCreateCsrsv2Info.argtypes = [ctypes.c_void_p]
def cusparseCreateCsrsv2Info():
    """
    Create Csrisv2Info object (triangular solve info)
    """
    info = ctypes.c_void_p()
    status = _libcusparse.cusparseCreateCsrsv2Info(ctypes.byref(info))
    cusparseCheckStatus(status)
    return info


_libcusparse.cusparseDcsrilu02_bufferSize.restype = int
_libcusparse.cusparseDcsrilu02_bufferSize.argtypes = \
    [ctypes.c_void_p,       # cusparseHandle_t         handle
     ctypes.c_int,          # int                      m
     ctypes.c_int,          # int                      nnz
     ctypes.c_void_p,       # const cusparseMatDescr_t descrA,
     ctypes.c_void_p,       # double*                  csrValA,
     ctypes.c_void_p,       # const int*               csrRowPtrA,
     ctypes.c_void_p,       # const int*               csrColIndA,
     ctypes.c_void_p,       # csrilu02Info_t           info,
     ctypes.c_void_p]       # int*                     pBufferSizeInBytes
def cusparseDcsrilu02_bufferSize(handle, m, nnz,
                                 descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                                 infoA):
    """
    Get buffer size for ilu0
    """
    pBufferSize = ctypes.c_int(0)
    status = _libcusparse.cusparseDcsrilu02_bufferSize(
                                 handle, m, nnz,
                                 descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                                 infoA, ctypes.byref(pBufferSize))
    cusparseCheckStatus(status)
    return pBufferSize.value


_libcusparse.cusparseDcsrsv2_bufferSize.restype = int
_libcusparse.cusparseDcsrsv2_bufferSize.argtypes = \
    [ctypes.c_void_p,       # cusparseHandle_t         handle
     ctypes.c_void_p,       # cusparseOperation_t      transA
     ctypes.c_int,          # int                      m
     ctypes.c_int,          # int                      nnz
     ctypes.c_void_p,       # const cusparseMatDescr_t descrA,
     ctypes.c_void_p,       # double*                  csrValA,
     ctypes.c_void_p,       # const int*               csrRowPtrA,
     ctypes.c_void_p,       # const int*               csrColIndA,
     ctypes.c_void_p,       # csrsv2Info_t             info,
     ctypes.c_void_p]       # int*                     pBufferSizeInBytes
def cusparseDcsrsv2_bufferSize(handle, transA, m, nnz,
                                descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                                infoA):
    """
    Get buffer size for triangular solve
    """
    pBufferSize = ctypes.c_int(0)
    status = _libcusparse.cusparseDcsrsv2_bufferSize(
                                 handle, transA, m, nnz,
                                 descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                                 infoA, ctypes.byref(pBufferSize))
    cusparseCheckStatus(status)
    return pBufferSize.value


_libcusparse.cusparseDcsrilu02_analysis.restype = int
_libcusparse.cusparseDcsrilu02_analysis.argtypes = \
    [ctypes.c_void_p,       # cusparseHandle_t         handle,
     ctypes.c_int,          # int                      m,
     ctypes.c_int,          # int                      nnz,
     ctypes.c_void_p,       # const cusparseMatDescr_t descrA,
     ctypes.c_void_p,       # const double*            csrValA,
     ctypes.c_void_p,       # const int*               csrRowPtrA,
     ctypes.c_void_p,       # const int*               csrColIndA,
     ctypes.c_void_p,       # csrilu02Info_t           info,
     ctypes.c_void_p,       # cusparseSolvePolicy_t    policy,
     ctypes.c_void_p]       # void*                    pBuffer
def cusparseDcsrilu02_analysis(handle, m, nnz,
                               descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                               infoA, policyA, pBuffer):
    """
    Analysis phase for ilu0
    """
    status = _libcusparse.cusparseDcsrilu02_analysis(
                                 handle, m, nnz,
                                 descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                                 infoA, policyA, pBuffer)
    cusparseCheckStatus(status)


_libcusparse.cusparseDcsrsv2_analysis.restype = int
_libcusparse.cusparseDcsrsv2_analysis.argtypes = \
    [ctypes.c_void_p,       # cusparseHandle_t         handle,
     ctypes.c_void_p,       # cusparseOperation_t      transA,
     ctypes.c_int,          # int                      m,
     ctypes.c_int,          # int                      nnz,
     ctypes.c_void_p,       # const cusparseMatDescr_t descrA,
     ctypes.c_void_p,       # const double*            csrValA,
     ctypes.c_void_p,       # const int*               csrRowPtrA,
     ctypes.c_void_p,       # const int*               csrColIndA,
     ctypes.c_void_p,       # csrsv2Info_t             info,
     ctypes.c_void_p,       # cusparseSolvePolicy_t    policy,
     ctypes.c_void_p]       # void*                    pBuffer
def cusparseDcsrsv2_analysis(handle, transA, m, nnz,
                             descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                             infoA, policyA, pBuffer):
    """
    Analysis phase for triangular solve
    """
    status = _libcusparse.cusparseDcsrsv2_analysis(
                                 handle, transA, m, nnz,
                                 descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                                 infoA, policyA, pBuffer)
    cusparseCheckStatus(status)


_libcusparse.cusparseDcsrilu02.restype = int
_libcusparse.cusparseDcsrilu02.argtypes = \
    [ctypes.c_void_p,       # cusparseHandle_t         handle,
     ctypes.c_int,          # int                      m,
     ctypes.c_int,          # int                      nnz,
     ctypes.c_void_p,       # const cusparseMatDescr_t descrA,
     ctypes.c_void_p,       # const double*            csrValA,
     ctypes.c_void_p,       # const int*               csrRowPtrA,
     ctypes.c_void_p,       # const int*               csrColIndA,
     ctypes.c_void_p,       # csrilu02Info_t           info,
     ctypes.c_void_p,       # cusparseSolvePolicy_t    policy,
     ctypes.c_void_p]       # void*                    pBuffer
def cusparseDcsrilu02(handle, m, nnz,
                      descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                      infoA, policyA, pBuffer):
    """
    Perform ilu0 decomposition
    """
    status = _libcusparse.cusparseDcsrilu02(
                                 handle, m, nnz,
                                 descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                                 infoA, policyA, pBuffer)
    cusparseCheckStatus(status)


_libcusparse.cusparseDcsrsv2_solve.restype = int
_libcusparse.cusparseDcsrsv2_solve.argtypes = \
    [ctypes.c_void_p,       # cusparseHandle_t         handle,
     ctypes.c_void_p,       # cusparseOperation_t      transA,
     ctypes.c_int,          # int                      m,
     ctypes.c_int,          # int                      nnz,
     ctypes.c_void_p,       # const double*            alpha,
     ctypes.c_void_p,       # const cusparseMatDescr_t descrA,
     ctypes.c_void_p,       # const double*            csrValA,
     ctypes.c_void_p,       # const int*               csrRowPtrA,
     ctypes.c_void_p,       # const int*               csrColIndA,
     ctypes.c_void_p,       # csrsv2Info_t             info,
     ctypes.c_void_p,       # const double*            x,
     ctypes.c_void_p,       # double*                  y,
     ctypes.c_void_p,       # cusparseSolvePolicy_t    policy,
     ctypes.c_void_p]       # void*                    pBuffer)
def cusparseDcsrsv2_solve(handle, transA, m, nnz, alpha,
                          descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                          infoA, x, y, policyA, pBuffer):
    """
    Perform triangular solve
    """
    status = _libcusparse.cusparseDcsrsv2_solve(
                                 handle, transA, m, nnz, alpha,
                                 descrA, dcsrVal, dcsrIndPtr, dcsrColInd,
                                 infoA, x, y, policyA, pBuffer)
    cusparseCheckStatus(status)


# ILU(0) decomposition and solve object
# Similar to scipy.sparse.linalg.spilu
# Based on the example in cuSparse library docs
class cuspilu:
    def __init__(self, A, inplace=False):
        """
        Create object with solve method solving precondition problem M*x=b

        M is the result of ILU(0) decomposition, i.e. M=L*U
        """
        if not isinstance(A, cupyx.scipy.sparse.csr_matrix):
            M = cupyx.scipy.sparse.csr_matrix(A)
        else:
            M = A.copy() if not inplace else A
        self._M = M
        self.handle = cusparseCreate()
        self.dcsrVal = M.data.data.ptr
        self.dcsrIndPtr = M.indptr.data.ptr
        self.dcsrColInd = M.indices.data.ptr
        self.m = ctypes.c_int(M.shape[0])
        self.nnz = ctypes.c_int(M.nnz)
        self.descrA = cusparseCreateMatDescr()  # to M
        cusparseSetMatType(self.descrA, CUSPARSE_MATRIX_TYPE_GENERAL)
        self.descrL = cusparseCreateMatDescr()
        cusparseSetMatType(self.descrL, CUSPARSE_MATRIX_TYPE_GENERAL)
        cusparseSetMatFillMode(self.descrL, CUSPARSE_FILL_MODE_LOWER)
        cusparseSetMatDiagType(self.descrL, CUSPARSE_DIAG_TYPE_UNIT)
        self.descrU = cusparseCreateMatDescr()
        cusparseSetMatType(self.descrU, CUSPARSE_MATRIX_TYPE_GENERAL)
        cusparseSetMatFillMode(self.descrU, CUSPARSE_FILL_MODE_UPPER)
        cusparseSetMatDiagType(self.descrU, CUSPARSE_DIAG_TYPE_NON_UNIT)
        self.infoA = cusparseCreateCsrilu02Info()
        self.infoL = cusparseCreateCsrsv2Info()
        self.infoU = cusparseCreateCsrsv2Info()
        self.policyA = CUSPARSE_SOLVE_POLICY_NO_LEVEL
        self.policyL = CUSPARSE_SOLVE_POLICY_NO_LEVEL
        self.policyU = CUSPARSE_SOLVE_POLICY_USE_LEVEL
        self.transL = CUSPARSE_OPERATION_NON_TRANSPOSE
        self.transU = CUSPARSE_OPERATION_NON_TRANSPOSE
        self.alpha = ctypes.c_double(1.)
        self.alpha_ref = ctypes.byref(self.alpha)
        pBufferSizeA = cusparseDcsrilu02_bufferSize(self.handle,
                                                    self.m,
                                                    self.nnz,
                                                    self.descrA,
                                                    self.dcsrVal,
                                                    self.dcsrIndPtr,
                                                    self.dcsrColInd,
                                                    self.infoA)
        pBufferSizeL = cusparseDcsrsv2_bufferSize(self.handle,
                                                  self.transL,
                                                  self.m,
                                                  self.nnz,
                                                  self.descrL,
                                                  self.dcsrVal,
                                                  self.dcsrIndPtr,
                                                  self.dcsrColInd,
                                                  self.infoL)
        pBufferSizeU = cusparseDcsrsv2_bufferSize(self.handle,
                                                  self.transU,
                                                  self.m,
                                                  self.nnz,
                                                  self.descrU,
                                                  self.dcsrVal,
                                                  self.dcsrIndPtr,
                                                  self.dcsrColInd,
                                                  self.infoU)
        self.pBufferSize = max(pBufferSizeA, pBufferSizeL, pBufferSizeU)
        self.pBuffer = cupy.cuda.alloc(self.pBufferSize)  # cupy allocator
        # analysis
        cusparseDcsrilu02_analysis(self.handle,
                                   self.m,
                                   self.nnz,
                                   self.descrA,
                                   self.dcsrVal,
                                   self.dcsrIndPtr,
                                   self.dcsrColInd,
                                   self.infoA,
                                   self.policyA,
                                   self.pBuffer.ptr)
        self.pBuffer = cupy.cuda.alloc(self.pBufferSize)  # cupy allocator
        cusparseDcsrsv2_analysis(self.handle,
                                 self.transL,
                                 self.m,
                                 self.nnz,
                                 self.descrL,
                                 self.dcsrVal,
                                 self.dcsrIndPtr,
                                 self.dcsrColInd,
                                 self.infoL,
                                 self.policyL,
                                 self.pBuffer.ptr)
        self.pBuffer = cupy.cuda.alloc(self.pBufferSize)  # cupy allocator
        cusparseDcsrsv2_analysis(self.handle,
                                 self.transU,
                                 self.m,
                                 self.nnz,
                                 self.descrU,
                                 self.dcsrVal,
                                 self.dcsrIndPtr,
                                 self.dcsrColInd,
                                 self.infoU,
                                 self.policyU,
                                 self.pBuffer.ptr)
        # decomposition
        self.pBuffer = cupy.cuda.alloc(self.pBufferSize)  # cupy allocator
        cusparseDcsrilu02(self.handle,
                          self.m,
                          self.nnz,
                          self.descrA,
                          self.dcsrVal,
                          self.dcsrIndPtr,
                          self.dcsrColInd,
                          self.infoA,
                          self.policyA,
                          self.pBuffer.ptr)

    def solve(self, b):
        """Solve precondition problem for b - right hand side."""
        b = cupy.asarray(b)
        z = cupy.zeros_like(b)
        x = cupy.zeros_like(b)
        db = b.data.ptr
        dz = z.data.ptr
        dx = x.data.ptr
        self.pBuffer = cupy.cuda.alloc(self.pBufferSize)  # cupy allocator
        # solve Lz=b
        cusparseDcsrsv2_solve(self.handle,
                              self.transL,
                              self.m,
                              self.nnz,
                              self.alpha_ref,
                              self.descrL,
                              self.dcsrVal,
                              self.dcsrIndPtr,
                              self.dcsrColInd,
                              self.infoL,
                              db,
                              dz,
                              self.policyL,
                              self.pBuffer.ptr)
        # solve U*x=z
        self.pBuffer = cupy.cuda.alloc(self.pBufferSize)  # cupy allocator
        cusparseDcsrsv2_solve(self.handle,
                              self.transU,
                              self.m,
                              self.nnz,
                              self.alpha_ref,
                              self.descrU,
                              self.dcsrVal,
                              self.dcsrIndPtr,
                              self.dcsrColInd,
                              self.infoU,
                              dz,
                              dx,
                              self.policyU,
                              self.pBuffer.ptr)
        return x


# def cucg(A, b, x0=None, M=None, tol=1e-8, info=False):
#     """
#     A function to solve [A]{x} = {b} linear equation system with the 
#     conjugate gradient method.
#     More at: http://en.wikipedia.org/wiki/Conjugate_gradient_method
#     ========== Parameters ==========
#     A : matrix 
#         A real symmetric positive definite matrix.
#     b : vector
#         The right hand side (RHS) vector of the system.
#     x : vector
#         The starting guess for the solution.
#     """
#     x = x0
#     r = b - A*x
#     p = r
#     rsold = r.dot(r)
    
#     for i in range(len(b)):
#         Ap = A*p
#         alpha = rsold / p.dot(Ap)
#         x = x + alpha * p
#         r = r - alpha * Ap
#         rsnew = r.dot(r)
#         if info:
#             print(i, rsnew)
#         if math.sqrt(float(rsnew)) < tol:
#             break
#         p = r + (rsnew/rsold)*p
#         rsold = rsnew
#     return x


# def conjgrad2(A, b, x, M, info=False):
#     """
#     A function to solve [A]{x} = {b} linear equation system with the 
#     conjugate gradient method.
#     More at: http://en.wikipedia.org/wiki/Conjugate_gradient_method
#     ========== Parameters ==========
#     A : matrix 
#         A real symmetric positive definite matrix.
#     b : vector
#         The right hand side (RHS) vector of the system.
#     x : vector
#         The starting guess for the solution.
#     """  
#     r = b - A*x
#     z = M(r)
#     p = z
#     rsold = r.dot(z)
    
#     for i in range(len(b)):
#         Ap = A*p
#         alpha = rsold / p.dot(Ap)
#         x = x + alpha*p
#         r = r - alpha*Ap
#         z = M(r)
#         rsnew = r.dot(z)
#         # c = cupy.dot(cupy.transpose(r), r)
#         if info:
#             print(i, rsnew)
#         if math.sqrt(float(rsnew)) < 1e-8:
#             break
#         p = z + (rsnew/rsold)*p
#         rsold = rsnew
#     return x



# import numpy
# import cupy, cupyx
# from fempy.models import elastic

# class Thermal3D(elastic.LinearElastic3D):
#     def setup_domain(self):
#         from fempy.geometry.shapes import Box
#         self.geometry = Box(10, 1, 10, elsize=0.35)
#         self.domain = self.geometry.gmsh.domain(2)

#     def setup_model(self):
#         self.bcs['left'] = [False, True, False]
#         self.bcs['right'] = [False, True, False]
#         self.bcs['back*left*bottom'] = [True, True, True]
#         self.bcs['front*left*bottom'] = [False, True, True]
#         self.ev(20000., 0.3)
#         self.alpha(1e-4)
#         self.T[:] += 1*self.domain.gcoors[..., 0]
# m = Thermal3D()
# A = m.jac
# b = m.rhs.field.ravel()
# bcsr = m.bcs.field.ravel()
# A = A[~bcsr]
# A = A[:, ~bcsr]
# A = A.tocsr()  # CSR slicing is broken!
# # A = cupyx.scipy.sparse.csr_matrix(A.get())
# b = b[~bcsr]

# LU = cuspilu(A)
# x = LU.solve(b)


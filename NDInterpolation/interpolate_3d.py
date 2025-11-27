from scipy.spatial import Delaunay
import pickle

class Interpolate_3D:  
    def __init__(self, triangulation, xm,ym,zm, simplices_filename=None):
        """
        triangulation: Delaunay triangulation of the orgininal data generated with scipy.spatial.Delaunay
        
        xm,ym,zm: e.g. meshgrid coordinates to interpolate data on
        
        simplices_filename: string, optional filename to save and load the simplices information for faster performance. The default is None.
        """    

        n = xm.size # numberof points to interpolate
        m = xm.ndim # number of dimensions of coordinate arrays
        shape = xm.shape
        simplices = None

        if simplices_filename:
            try:
                print("  try to load triangulation simplices for meshgrid from", simplices_filename, end=" ... ")
                with open(simplices_filename, 'rb') as f:
                    simplices = pickle.load(f)
            except:
                print("  file not found - generating simplices indices for meshgrid", end=" ... ")
        
        if simplices is None:
            simplices=triangulation.find_simplex(np.transpose(
                    [xm, ym, zm], 
                    axes=[i+1 for i in range(m)] + [0]))
            if simplices_filename:
                print("  saving triangulation simplices for meshgrid to ", filename, end=" ... ")
                with open(filename, 'wb') as f:
                        pickle.dump(simplices, 
                                    f, pickle.HIGHEST_PROTOCOL)
        
        shape_interp = shape + (4,) 
        print("  generating", "x".join([str(n) for n in shape_interp]), 
              "point index/weight table for interpolation", end=" ... ")
        self.i_points = np.zeros(shape_interp, dtype=np.int32)
        self.weights = np.zeros(shape_interp)
       
        for indices in np.ndindex(shape):
            x = np.array([xm[indices], ym[indices], zm[indices]])                    
            i_simplex = simplices[indices]
            self.i_points[indices] = triangulation.simplices[i_simplex]
            transform = triangulation.transform[i_simplex]
            """
            transform : ndarray of double, shape (nsimplex, ndim+1, ndim)
                Affine transform from ``x`` to the barycentric coordinates ``c``.
                This is defined by::
            
                    T c = x - r   =>  c = T^-1 (x - r) 
            
                At vertex ``j``, ``c_j = 1`` and the other coordinates zero.
            
                For simplex ``i``, ``transform[i,:ndim,:ndim]`` contains
                inverse of the matrix ``T``, and ``transform[i,ndim,:]``
                contains the vector ``r``.
            """
            T_inv = transform[:3,:]
            r = transform[3,:]
            c = T_inv.dot(np.transpose(x - r))
            self.weights[indices][:3] = c
            self.weights[indices][3] = 1 - np.sum(c)

    def interpolate(self, field):
        return np.sum(field[self.i_points] * self.weights, axis=-1)

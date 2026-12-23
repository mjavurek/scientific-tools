import numpy as np
from scipy.spatial import Delaunay
import pickle
import measure_runtime

class Interpolate_3D:  
    def __init__(self):
        self.triangulation = None
        self.interpolation = None
        self.load_interpolation = True # try to load interpolation unless triangulation check failed
    
    def is_ready(self):
        return self.triangulation and self.interpolation
    
    def triangulation_error(self):
        # check if the points of the triangulation are the same as x,y,z
        coord_error = np.linalg.norm(self.triangulation._points - 
                       np.array([self.x, self.y, self.z]).T)
        return coord_error    
    
    def set_source_coordinates(self, x,y,z, triangulation_filename=None):
        self.x = x
        self.y = y
        self.z = z
        self.n_nodes = x.size
        
        # try to load triangulation
        if self.triangulation is None:
            try:
                print("  try to load triangulation from", triangulation_filename, end=" ... ")
                with Measure_Runtime(): #  21.3 s
                    with open(triangulation_filename, 'rb') as f:
                        self.triangulation = pickle.load(f)
                n = self.triangulation.points.shape[0]
                print("  triangulation loaded for %d nodes." % n)
            except:
                print("  failed.")
                pass
                
        # check if triangulation fits actual coordinates
        if self.triangulation: # hasattr(self, "triangulation"):
            n = self.triangulation.points.shape[0]
            if n!=self.n_nodes:
                print("  *** wrong node number - starting new triangulation.")
                self.triangulation = None
                self.interpolation = None
            else:    
                coord_error = self.triangulation_error()
                print(" ", coord_error, "difference between triangulation and loaded coordinates:", 
                       end="")
                if coord_error == 0: 
                    print(" skipping triangulation.")
                else:
                    print(" *** invalid triangulation! clearing exisiting triangulation and interpolation.")
                    self.triangulation = None
                    self.interpolation = None
                    self.load_interpolation = False

        # perform triangulation and save it
        if self.triangulation is None:    
            print("  triangulation for %d nodes ... " % len(self.x), end="")
            with Measure_Runtime():
                self.triangulation = Delaunay(np.array([self.x, self.y, self.z]).T, 
                                          qhull_options="QJ")
            print("  saving triangulation to", triangulation_filename, end=" ... ")
            with Measure_Runtime():
                with open(triangulation_filename, 'wb') as f:
                    pickle.dump(self.triangulation, 
                                f, pickle.HIGHEST_PROTOCOL)


    def set_target_coordinates(self, x,y,z, 
                               simplices_filename=None, 
                               interpolation_filename=None):
        """
        triangulation: Delaunay triangulation of the orgininal data
        
        xm,ym,zm: meshgrid coordinates to interpolate data on
        
        simplices_filename: string, optional filename to save and load the simplices information for faster performance. The default is None.
        """    

        n = x.size # number of points to interpolate
        m = x.ndim # number of dimensions of coordinate arrays
        shape = x.shape
        simplices = None

        if interpolation_filename and self.load_interpolation:
            try:
                print("  try to load interpolation indices and weights for",
                      "meshgrid from", interpolation_filename, end=" ... ")
                with Measure_Runtime(): #  
                    with open(interpolation_filename, 'rb') as f:
                        data = pickle.load(f)
                if data["i_points"].shape[:-1] == shape:
                    print("  interpolation indices and weights for", shape, "points loaded.")
                else:
                    print("  shape of interpolation indices and weights ",
                          "loaded", data["i_points"].shape[:-1], 
                          "does not fit shape of gridpoints in xm", shape)
                    raise
                self.interpolation = data
                return
            except:
                print("  file not found - generating data for interpolation.")


        if simplices_filename and self.load_interpolation:
            try:
                print("  try to load triangulation simplices for meshgrid from", simplices_filename, end=" ... ")
                with Measure_Runtime(): #  
                    with open(simplices_filename, 'rb') as f:
                        simplices = pickle.load(f)
            except:
                print("  file not found - generating simplices indices for meshgrid", end=" ... ")
        
        if simplices is None:
            print(" estimated time: %.1f min ... " % (16.8/225883 * n), end="")
            with Measure_Runtime():   # zmin=-0.600: 2229.6 s;  zmin=-2.000:  5205.5 s
                simplices=self.triangulation.find_simplex(np.transpose(
                    [x, y, z], 
                    axes=[i+1 for i in range(m)] + [0]))
            if simplices_filename:
                print("  saving triangulation simplices for meshgrid to ", simplices_filename, end=" ... ")
                with Measure_Runtime():
                    with open(simplices_filename, 'wb') as f:
                        pickle.dump(simplices, 
                                    f, pickle.HIGHEST_PROTOCOL)
        
        shape_interp = shape + (4,) 
        print("  generating", "x".join([str(n) for n in shape_interp]), 
              "point index/weight table for interpolation", end=" ... ")
        self.interpolation = dict(
            i_points = np.zeros(shape_interp, dtype=np.int32),
            weights = np.zeros(shape_interp)
        )
       
        tri = self.triangulation
        with Measure_Runtime():
            for indices in np.ndindex(shape):
                xs = np.array([x[indices], y[indices], z[indices]])                    
                i_simplex = simplices[indices]
                self.interpolation["i_points"][indices] = tri.simplices[i_simplex]
                transform = tri.transform[i_simplex]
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
                c = T_inv.dot(np.transpose(xs - r))
                self.interpolation["weights"][indices][:3] = c
                self.interpolation["weights"][indices][3] = 1 - np.sum(c)
        
        if interpolation_filename:
            print("  saving interpolation indices and weights to ", interpolation_filename, end=" ... ")
            with Measure_Runtime():
                with open(interpolation_filename, 'wb') as f:
                    pickle.dump(self.interpolation, #dict(i_points = self.i_points, weights = self.weights), 
                                f, pickle.HIGHEST_PROTOCOL)


    def interpolate(self, field):
        return np.sum(field[self.interpolation["i_points"]] * 
                      self.interpolation["weights"], axis=-1)


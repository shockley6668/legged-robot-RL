import numpy as np,trimesh
def sliced(p,N=500):
    """mass properties at unit density from z slices (signed 2D polygon moments): works for meshes with a few open edges"""
    e=np.linspace(p.bounds[0,2],p.bounds[1,2],N+1); h=e[1]-e[0]; S=np.zeros(10)
    for z in (e[1:]+e[:-1])/2:
        q,f_=trimesh.intersections.mesh_plane(p,[0,0,1],[0,0,z+h*1e-3],return_faces=True); t=np.cross([0,0,1],p.face_normals[f_])[:,:2]; a,b=q[:,0,:2],q[:,1,:2]; sg=np.sign(((b-a)*t).sum(1)); x0,y0,x1,y1=*a.T,*b.T; c=sg*(x0*y1-x1*y0)
        A_=c.sum()/2; X_=((x0+x1)*c).sum()/6; Y_=((y0+y1)*c).sum()/6
        S+=h*np.array([A_,X_,Y_,A_*z,((x0*x0+x0*x1+x1*x1)*c).sum()/12,((y0*y0+y0*y1+y1*y1)*c).sum()/12,A_*(z*z+h*h/12),((x0*y1+2*x0*y0+2*x1*y1+x1*y0)*c).sum()/24,X_*z,Y_*z])
    V=S[0]; c=S[1:4]/V; C=np.array([[S[4],S[7],S[8]],[S[7],S[5],S[9]],[S[8],S[9],S[6]]])-V*np.outer(c,c); return V,c,np.trace(C)*np.eye(3)-C

"""Waist joint: loads from the current mass model, RA5008 crossed-roller static safety, bolt tension, stop load. Quasi-static hand calculation, no FEA."""
import numpy as np,xml.etree.ElementTree as ET,build_robot as B
r=ET.parse(B.H+'/urdf/humanoid.urdf').getroot(); up={'torso_link'}; ch=True
while ch:
    ch=False
    for j in r.findall('joint'):
        p,c=j.find('parent').get('link'),j.find('child').get('link')
        if p in up and c not in up: up.add(c); ch=True
M=0;C=np.zeros(3)
for l in r.findall('link'):
    if l.get('name') in up: i=l.find('inertial'); m=float(i.find('mass').get('value')); M+=m; C+=m*(np.array([float(x) for x in i.find('origin').get('xyz').split()])+B.ORG[l.get('name')])*1000
C/=M; h=C[2]-154.5; ex=np.hypot(C[0]-B.CX,C[1]-B.CY); print(f'above waist: {M:.2f} kg, CoM x {C[0]:.1f} z {C[2]:.1f} mm = {h:.0f} mm above bearing plane, {ex:.0f} mm off axis')
C0=7190.; dpw=58e-3
for g in(1,2,3):
    F=M*9.81*g; Mo=F*np.hypot(h,ex)/1000; Fa=M*9.81*g; P0=F+2*Mo/dpw+.44*Fa
    bolt=lambda n,rad,Mx:2*Mx/(n*rad)
    print(f'{g} g side/front: moment {Mo:.1f} Nm  bearing P0 {P0:.0f} N  static safety {C0/P0:.1f}  | M3 tension: flange-plate(6@r36) {bolt(6,.036,Mo):.0f} N, hub-flange(6@r21.5) {bolt(6,.0215,Mo):.0f} N, housing-base(6@r42) {bolt(6,.042,F*np.hypot(h+49.5,ex)/1000):.0f} N')
print('M3 8.8 preload ~2000 N, proof ~2900 N; yaw stop: 11 Nm peak at r 51.5 -> %.0f N'%(11/.0515))

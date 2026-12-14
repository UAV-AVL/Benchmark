# Ground Truth and Alignment

<p align="justify">
This document describes how the AnyVisLoc pose ground truth and reference maps were prepared. The released data are intended for <strong>horizontal UAV visual localization in a scene-local coordinate system</strong>.
</p>


## UAV Images and Aerial Reference Maps

<p align="justify">
The original UAV poses were obtained from two sources. Part of the UAV images was collected with <strong>Real-Time Kinematic Global Positioning System (RTK GPS)</strong>, providing centimeter-level positioning accuracy. The remaining images used standard <strong>GPS</strong>, whose error is generally within approximately <strong>10 m</strong>; within one flight, however, the systematic bias is usually similar across images.
</p>

<p align="justify">
Since raw GPS positions may contain non-negligible errors, especially for standard GPS flights, we use an aerial-photogrammetry workflow based on <strong>Structure from Motion (SfM)</strong> to improve the relative accuracy between UAV images and aerial reference maps. Specifically, we refine all camera poses and intrinsics, reconstruct a 3D model from dense inter-image correspondences, and then generate the aerial orthomosaic and its <strong>Digital Surface Model (DSM)</strong> by orthographic projection. In this way, the final UAV poses, aerial reference map (orthomosaic) and aerial DSM are constructed in a consistent local geometry, rather than relying only on the raw GPS measurements.
</p>

<p align="justify">
To verify this relative geometric relationship, we manually selected corresponding points between UAV images and aerial reference maps and solved the <strong>Perspective-n-Point (PnP)</strong> problem. The resulting error was within <strong>0.5 m</strong>. Considering the uncertainty associated with manual point selection and the decimeter-level resolution of the DSM, we regard the released UAV pose ground truth as sufficiently accurate and appropriate for localization evaluation, particularly for success-rate thresholds of <strong>3 m, 5 m, and 10 m</strong>.
</p>

<p align="justify">
Although most regions in the aerial reference maps are well reconstructed, some local areas still exhibit distortion, blur, or ghosting around buildings, as shown in Figure 1. These artifacts are difficult to avoid in large and complex urban scenes, where the reconstruction images cannot fully cover all viewing directions and some data were collected years apart. Such imperfections can therefore be viewed as <strong>practical challenges</strong> for high-precision UAV visual localization using aerial reference maps, as well as <strong>valuable directions</strong> for future research.
</p>
<p align="center">
  <img src="../assets/gt/aerial_reference_artifacts.png" alt="Examples of aerial reference distortion, blur, and ghosting" width="72%"/>
</p>
<p align="center">
  <em>Figure 1. Examples of well constructed regions and some minor artifacts in aerial reference maps.</em>
</p>



## UAV Images and Satellite Reference Maps

<p align="justify">
For the satellite-reference setting, directly matching UAV images to satellite images for ground-truth correction is not practical because of the large differences in viewpoint, scale, appearance, and occlusion. Instead, since the UAV images have already been accurately aligned with the aerial reference maps, we use the aerial reference maps as an intermediate bridge to improve the satellite-reference alignment.
</p>


<p align="justify">
Specifically, we manually selected ground control points between the aerial and satellite reference maps using professional remote-sensing software, as illustrated in Figure 2. We then warped each satellite reference map to the aerial reference map to correct its overall geographic offset and reduce the coordinate discrepancy between the satellite reference and UAV poses.
</p>
<p align="center">
  <img src="../assets/gt/satellite_control_points.png" alt="Manual ground control point selection between aerial and satellite reference maps" width="72%"/>
</p>


<p align="center">
  <em>Figure 2. Illustration of manual ground control point selection between the aerial reference map and the satellite reference map for satellite-to-aerial warping.</em>
</p>

<p align="justify">
After manual inspection, the mean relative error between the warped satellite map and the aerial reference map is within <strong>1 m</strong>, as shown in Figures 3a and 3b. However, the error can exceed 1 m in a small number of regions, mainly because the original satellite imagery may contain local georeferencing distortions, especially in rapidly changing urban areas, as shown in Figure 3d. In addition, satellite images are not perfectly orthorectified. Although we carefully selected near-nadir historical imagery from Google Earth, buildings may still show a leaning effect, as shown in Figure 3c. Therefore, when selecting control points, we mainly use roads and other areas with approximately consistent elevation, rather than building roofs, so that the warped satellite imagery is well aligned with the aerial reference map in these stable ground regions.
</p>
<p align="justify">
The public satellite DSM has a coarse resolution of <strong>30 m</strong>, which is much larger than the typical offset between the satellite and aerial reference maps. Therefore, we do not further correct the geographic coordinates of the satellite DSM. These remaining factors, including local satellite distortion, non-orthorectified building lean, and coarse DSM resolution, represent realistic engineering challenges for low-altitude UAV visual localization with satellite references and provide meaningful directions for future research.
</p>


<p align="center">
  <img src="../assets/gt/satellite_alignment.png" alt="Satellite-to-aerial alignment and residual challenges" width="92%"/>
</p>
<p align="center">
  <em>Figure 3. Satellite-to-aerial alignment. (a–b) Representative well-aligned areas; (c) building lean caused by non-orthorectified satellite imagery; (d) an example of local residual distortion.</em>
</p>


## Coordinate Sanitization and Recommended Use

<p align="justify">
To protect the geographic privacy of the data-collection sites, we use the upper-left geographic coordinate of the aerial reference map as the origin of a new local coordinate system. Original UAV longitude and latitude values are first converted into <strong>Universal Transverse Mercator (UTM)</strong> coordinates and then transformed into the local metric coordinate system. Meanwhile, UAV heights and DSM elevations are shifted by subtracting the mean elevation of the original DSM.
</p>

> <p align="justify"><strong>Important: Do not use AnyVisLoc to benchmark UAV height estimation or absolute-altitude estimation.</strong></p>

<p align="justify">
Because the original UAV images do not share a consistent elevation reference, and the released coordinates are intentionally sanitized, AnyVisLoc is designed for <strong>horizontal visual localization</strong>, not vertical localization.
</p>

<p align="justify">
Overall, we have corrected the main avoidable sources of relative pose and reference-map misalignment through <strong>SfM-based aerial reconstruction, manual PnP verification, and satellite-to-aerial control-point warping</strong>. The remaining imperfections do exist, but they also reflect practical engineering problems that need to be addressed, such as how to achieve robust UAV localization when reference maps contain local distortions or other unavoidable artifacts. These issues provide meaningful directions for future research. Researchers interested in further improving the ground truth are welcome to contact us.
</p>


## Camera Poses and Coordinate Conventions

The released `xyz` uses local map axes **east, south, up**. Its horizontal origin
is the aerial map origin. This is a left-handed axis convention. For geometry
libraries that require right-handed rigid poses, the dataloader additionally
returns `xyz_enu = [xyz[0], -xyz[1], xyz[2]]` and the derived transforms
`pose_c2w_enu` and `pose_w2c_enu`. Here ENU denotes the local projected-map
axes, not a new absolute geodetic or vertical datum.

The camera uses OpenCV axes: **X right, Y down, Z forward**. Write the released
`euler_deg` as `[r, t, y]`, where `t` is the tilt from nadir and `y` is clockwise
from map north. The explicit attitude conversion is

```text
R_c2enu = Rz(-y) @ Rx(t) @ Ry(r) @ diag(1, -1, -1)
C_enu   = [xyz[0], -xyz[1], xyz[2]]
X_enu   = R_c2enu @ X_camera + C_enu
X_camera = R_c2enu.T @ (X_enu - C_enu)
```

`Rx`, `Ry`, and `Rz` are standard right-handed active axis rotations. Angles
are converted from degrees to radians before evaluating them. This ordering
specifies the released photogrammetric angle convention, including nonzero
roll. Do not substitute a generic `Rz(y) @ Ry(t) @ Rx(r)` or a raw DJI gimbal
Euler conversion. With zero roll, the forward direction in east/south/up is
`[sin(y)*sin(t), -cos(y)*sin(t), -cos(t)]`. Thus zero tilt is nadir and 90 degrees
is horizontal. At nadir, heading cannot be recovered from the forward ray alone.

The raw NPZ `pose_c2w` and `pose_w2c` fields contain a **legacy Euler export**
whose rotation block was not converted into the same physical frame as its
translation. They are preserved byte-for-byte for compatibility, but should not
be used directly for physical rotation evaluation, ray projection, or footprint
construction. Use `make_enu_poses(xyz, euler_deg)` in `avl_pose.py` or the three
new dataloader fields. A direct OpenCV-camera mapping into east/south/up would
have a 3x3 block with determinant -1 because those map axes are left-handed.
It must not be passed to Rodrigues or quaternion routines as an SO(3) rotation.

The official horizontal-localization runners use `xyz` and `euler_deg`, not the
legacy pose matrices. Their inputs and scoring are unchanged by this additive
conversion. Previously trained models that used legacy rotation labels still
need their original label decoder. This change does not recalibrate images,
refine source attitudes, or remove the height/DSM datum limitations described
above. For footprint projection, convert all map/DSM coordinates into the same
frame, account for lens distortion, and reject rays that do not intersect the
chosen surface in front of the camera. Near-horizon views may have no finite
four-corner ground polygon.

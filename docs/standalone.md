# DSEpy without CloudCompare

The standalone program uses the same code and gives the same results as the CloudCompare plugin. It opens a point cloud from a file, shows the results in 3D and saves the classified cloud.

## Start

- **Executable (Windows):** unzip `DSEPy-windows.zip` in a folder and open `DSEPy.exe`. Python is not required.
- **With Python 3.10 or later:**

  ```
  python -m pip install -r requirements-standalone.txt
  python dsepy.py cloud.ply
  ```

## Build the executable

Run `build_windows.bat`. It uses Python 3.12 if it is installed; otherwise, the [Python install manager](https://docs.python.org/3/using/windows.html) downloads it into the `build_python` folder. The program is created in `dist\DSEPy` and the messages are saved in `build_log.txt`. The GitHub Actions workflow builds it as well and, when a version is tagged, adds it to a draft release.

## Files

| Format | Open | Save |
| :--- | :--- | :--- |
| PLY (ASCII, binary) | Coordinates, normals, RGB, scalar fields | Yes, binary |
| Text with columns (`.txt`, `.csv`, `.xyz`, `.asc`, `.pts`) | The meaning of each column can be chosen | Yes, `.txt` |

If the cloud has no normals, DSEpy can calculate them with the Hough transform of Boulch and Marlet, with the same parameters as the CloudCompare plugin. Please cite their work.

**Large coordinates** (above 10,000) are shifted for the calculation, and the original values are restored in the saved files.

## Fields of the saved cloud

| Field | Content |
| :--- | :--- |
| `DS` | Set of each point; 0 = unclassified |
| `cl` | Cluster, numbered from 1 in each set; 0 = none |
| `cl_J1`, `cl_J2`... | Clusters of one set; 0 in the other points |
| `A`, `B`, `C`, `D` | Plane of the cluster, in the coordinates of the saved file |
| `sigma` | Residual of the plane |

`A`, `B`, `C` and `D` are stored in double precision. A program that reads them in single precision loses accuracy with large coordinates.

In PLY files, the names start with `scalar_`, as in CloudCompare.

## Session

The colour rotation and the principal poles are saved in `<cloud>.dsepy.json`, next to the cloud, and restored when it is opened again.

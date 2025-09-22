# 3D Vision - NeRF vs Gaussain Splatting

# Abstract

This report compares **NeRF** and **Gaussian Splatting** for 3D scene reconstruction and rendering. NeRF uses deep neural networks to learn volumetric scene representations, producing high-quality results but requiring extensive training and dense input views. In contrast, Gaussian Splatting approximates scenes using 3D Gaussian primitives, offering faster and more efficient rendering with competitive visual quality. Experiments highlight the importance of input coverage, dataset quality, and training time, showcasing the strengths and limitations of both methods.

# Dataset Generation
- For dataset generation, multiple 2D images are captured from a range of viewpoints to achieve comprehensive coverage of the object.
- Multiple 2D images are captured from various perspectives to ensure complete object coverage.  
- Overlapping images are essential for accurate feature matching and reconstruction.  
- While straightforward, this method requires careful planning of angles and distances.  
- The quality of the point cloud depends on the number of images, their resolution, and the degree of overlap.  
- **Video Trick:** To increase the number of images and reduce errors from non-overlapping views, frames were extracted from a video. This approach enhances the image count and improves the accuracy of the reconstruction.



# Point Cloud Generation   

### The Generation of 3D Point Clouds  
Point clouds serve as an intermediate representation of the spatial structure of the object, capturing its shape and depth from various perspectives. This section discusses two tools for 3D point cloud generation that were used: **Colmap** and **OpenSfM**.

Each of these tools utilizes **Structure-from-Motion (SfM)** techniques to process overlapping 2D images, extracting key features, performing image matching, and reconstructing the 3D coordinates of the object. 

### Using Colmap

**1. Setup and Installation:**  
Colmap is an open-source tool for SfM and MVS. To install:  
- Download Colmap binaries or compile from source.  
- Ensure dependencies like CUDA and CMake are installed.  

**2. 3D Point Cloud Generation:**  
- Capture overlapping 2D images from various angles.  
- Use Colmap for feature extraction, matching, and running the SfM pipeline to generate a sparse point cloud.  
- Optionally, densify the point cloud using the MVS module.

**3. Outputs/Results:**  
- The output includes a `points3D.txt` file with 3D points and optional `.ply` or `.obj` files.  
- These results are ready for use in rendering pipelines like NeRF and Gaussian Splatting.

**4. Limitations:**  
- Colmap can produce sparse and often imprecise point clouds, making it unsuitable for certain applications, which was also seen in some of the experiments. As a result, I moved away from using Colmap and explored alternative SfM libraries.

### Using OpenSfM

**1. Setup and Installation:**  
OpenSfM is a Python-based library for SfM workflows. To install:  
- Clone the OpenSfM repository from its GitHub page.  
- Set up the Python environment with dependencies using `pip install -r requirements.txt`.  
- Ensure that your system has Python and necessary libraries like NumPy, OpenCV, and SciPy installed. 
- Alternatively you can use sbstnkll/opensfm:opensfm docker image, to build or generate point clouds from image directory. 

**2. 3D Point Cloud Generation:**  
- Prepare a directory containing the captured 2D images of the object.  
- Run the OpenSfM pipeline by configuring the `config.yaml` file and executing the pipeline script.  
- The software automatically handles feature detection, matching, and reconstruction.  

**3. Outputs/Results:**  
- The output consists of a sparse point cloud in formats like `.json`.  
- This output is compatible with various 3D rendering tools for further processing.  

**4. Visualizations:**  

- **OpenSfM 3D Point Cloud**  
![](images/point_clouds.jpg)  
*OpenSfM 3D Point Cloud*

- **OpenSfM 3D Point Cloud: Elevation**  
![](images/point_cloud_elev.jpg)  
*OpenSfM 3D Point cloud (elevation map)*

- **OpenSfM 3D Point Cloud: Coloured*  
![](images/point_cloud_coloured.jpg)  
*OpenSfM 3D Point Cloud: (Coloured)*


# Gaussian Splatting

## Introduction

Gaussian Splattering is a novel method for efficiently rendering 3D scenes and objects using **anisotropic 3D Gaussian primitives**. Unlike traditional rendering techniques that rely on discrete meshes or voxel grids, Gaussian Splattering approximates surfaces using a collection of Gaussian functions that are projected and "splattered" onto a 2D screen space.  

In Gaussian Splattering, the scene is represented as a set of 3D Gaussians, each parameterized by its position $ \mathbf{x} \in \mathbb{R}^3 $, covariance matrix $ \Sigma $, opacity $ \alpha $, and color $ \mathbf{c} \in \mathbb{R}^3 $. Each Gaussian $ G_i $ contributes to the image formation as a smooth function projected into screen space.  

### Mathematical Framework  
A 3D Gaussian in space can be described as:  
$$
G_i(\mathbf{x}) = \exp\left(-\frac{1}{2} (\mathbf{x} - \mathbf{\mu}_i)^T \Sigma_i^{-1} (\mathbf{x} - \mathbf{\mu}_i)\right)
$$  
where:  
- $ \mathbf{\mu}_i \in \mathbb{R}^3 $ is the mean (position) of the Gaussian,  
- $ \Sigma_i \in \mathbb{R}^{3 \times 3} $ is the covariance matrix that determines the shape, scale, and orientation of the Gaussian.

When rendered, these 3D Gaussians are projected into a 2D screen space, resulting in a **2D Gaussian kernel** defined as:  
$$
G_i'(\mathbf{u}) = \alpha_i \cdot \exp\left(-\frac{1}{2} (\mathbf{u} - \mathbf{\mu}_i')^T \Sigma_i'^{-1} (\mathbf{u} - \mathbf{\mu}_i')\right)
$$  
where $ \mathbf{u} \in \mathbb{R}^2 $ is the screen-space coordinate, $ \mathbf{\mu}_i' $ is the projected position, and $ \Sigma_i' $ is the projected covariance matrix. Here, $ \alpha_i $ represents the opacity or contribution of the Gaussian to the final pixel color.  

The final pixel color $ \mathbf{C}_p $ is obtained by splatting all Gaussians onto the screen and performing an accumulation of their contributions:  
$$
\mathbf{C}_p = \sum_{i} G_i'(\mathbf{u}) \cdot \mathbf{c}_i
$$  
where $ \mathbf{c}_i $ is the color of the $ i $-th Gaussian.


## Gaussian Splatting Rendering Results

### Experimental Setup (OpenSplat)

#### Step 1: Clone the OpenSplat Repository

Use the following command to clone the OpenSplat repository from GitHub:

```bash
git clone https://github.com/pierotofy/OpenSplat OpenSplat
```

#### Step 2: Navigate to the Project Directory

Move into the cloned repository directory:

```bash
cd OpenSplat
```

#### Step 3: Create a Build Directory

Create a new `build` folder and switch to it:

```bash
mkdir build && cd build
```

#### Step 4: Configure and Build OpenSplat

Configure and build OpenSplat. Replace `/path/to/libtorch/` with the actual path to your **libtorch** installation:

```bash
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch/ .. && make -j$(nproc)
```

#### Step 5: Run and Train Gaussian Splatting

Run the Gaussian splatting training on your dataset. Replace `~/Downloads/OpenSfM/data/bottle` with the path to your dataset directory:

```bash
./opensplat ~/Downloads/OpenSfM/data/ganesha -n 1000
```

### Input Requirements

1. **Dataset of Images**  
   - A directory containing multiple 2D images of the scene or object captured from various viewpoints.  
   - Images should be in standard formats such as `.jpg` or `.png`.  

2. **Camera Poses**  
   - Camera intrinsic and extrinsic parameters corresponding to the input images.  
   - The poses can be generated using tools like **OpenSfM**, **COLMAP**, or similar Structure-from-Motion (SfM) pipelines.  
   - Typically provided in formats like JSON or text files.  

3. **LibTorch Installation**  
   - Ensure the **libtorch** library (PyTorch C++ API) is installed and its path is correctly specified during the build process.  

4. **System Requirements**  
   - A system with sufficient computational resources (e.g., **GPU** for faster computations).  
   - Compatible with Linux-based operating systems.  

### Output

1. **Trained Gaussian Splatting Model**  
   - A set of optimized **3D Gaussian primitives** representing the input scene or object.  

2. **Rendered Views**  
   - Novel 2D views of the object or scene generated using the trained Gaussian model.  

3. **Performance Metrics**  
   - Training progress information, including metrics such as iteration count and optimization status.  

4. **Model Checkpoints**  
   - Intermediate or final checkpoints saved for future inference or fine-tuning.  

5. **3D Visualization**  
   - Visualization of the Gaussian splats that can be projected into 2D space for inspection.  

### Experiments Performed


#### **Iterations: 100 Iterations**  

- **Execution Time:** 3 minutes  
- **Rendering Quality:** Basic, low-level detail  
- **Memory Consumption:** 1 GB  
- **Ease of Configuration:** Simple to adjust  
- **Real-Time Feasibility:** Highly suitable due to quick processing  

#### **Iterations: 500 Iterations**  

- **Execution Time:** 9 minutes  
- **Rendering Quality:** Noticeable improvement compared to Trial 1  
- **Memory Consumption:** 1 GB  
- **Ease of Configuration:** Straightforward tuning  
- **Real-Time Feasibility:** Suitable for faster workflows  


#### **Iterations: 1000 Iterations**  

- **Execution Time:** 21 minutes  
- **Rendering Quality:** Best output with maximum detail  
- **Memory Consumption:** 1.1 GB  
- **Ease of Configuration:** Minimal effort required  
- **Real-Time Feasibility:** Remains efficient despite longer training  

#### **Influence of Point Cloud Density**  

- **Point Cloud Density:** Manually reduced to three levels: Sparse (50%), Medium (75%), and Dense (100%).  
- **Iterations:** Fixed at 500.  
- **Execution Time:** Increases with higher point cloud density.  
- **Rendering Quality:** Minimal difference observed between Medium and Dense densities, with some views appearing cleaner in Medium due to reduced clutter. Sparse density resulted in noticeably lower quality.  
- **Memory Consumption:** Tracked and compared across density levels to evaluate resource efficiency.  
![](images/sparse.jpg)
*Sparse Point Cloud Density - 50%*
![](images/medium.jpg)
*Medium Point Cloud Density - 75%*
![](images/1.jpg)
*Full Point Cloud Density - 100%*

#### **Additional Parameters: Downscale Factor = 5, 100 Iterations**  

- **Execution Time:** 1.5 minutes (reduced time relative to Trial 1)  
- **Rendering Quality:** Lower fidelity compared to Trial 1  
- **Memory Consumption:** 0.9 GB  
- **Ease of Configuration:** User-friendly adjustments  
- **Real-Time Feasibility:** Very fast but lower quality  


#### **Additional Parameters: Spherical Harmonics Degree 5, 100 Iterations**  

- **Execution Time:** 18 minutes (slower than Trial 1)  
- **Rendering Quality:** Enhanced compared to the baseline (Trial 1)  
- **Memory Consumption:** 1.1 GB  
- **Ease of Configuration:** Straightforward tuning process  
- **Real-Time Feasibility:** Still viable but slower training  


#### **Additional Parameters: Spherical Harmonics Degree 5, 1000 Iterations**  

- **Execution Time:** 65 minutes (notably longer than Trial 2)  
- **Rendering Quality:** Substantial improvement over 500 iterations baseline  
- **Memory Consumption:** 1.2 GB  
- **Ease of Configuration:** Simple adjustments possible  
- **Real-Time Feasibility:** Longer processing time, yet remains optimized  


### Gaussian Splatting: Observations and Inference
![](images/1.jpg)
![](images/2.jpg)
![](images/3.jpg)
*3 Views of the Best render*

- **Number of Iterations:**  
    - Increasing the number of iterations enhances the clarity and smoothness of Gaussian splats by allowing finer adjustments during rendering.  
    - However, higher iterations significantly increase computational time, making it essential to balance quality with efficiency.  
    - **Observation:** For quick experimentation, lower iteration counts (e.g., **1000**) provide a reasonable trade-off between speed and output quality. For final renders, higher counts (e.g., **30000**) are recommended.  

- **Downscale Factor:**  
    - Reducing the downscale factor decreases the resolution of input images, leading to faster computations.  
    - Lower resolutions, however, result in less detailed Gaussian splats and may omit finer features.  
    - **Observation:** A downscale factor of **1** preserves image resolution and provides the best results, though higher factors (e.g., **2** or **4**) may be used for testing purposes on resource-constrained setups.  

- **Spherical Harmonics Degree:**  
    - Increasing the spherical harmonics degree improves lighting accuracy and overall quality by better capturing complex shading and reflections.  
    - Higher degrees also demand more computational resources, affecting rendering time.  
    - **Observation:** A degree of **5** provides a good balance between visual fidelity and computational cost, while degrees higher than 5 may be reserved for specific scenarios requiring superior lighting effects.  

- **Optimal Parameters:**  
    Based on observations, the following parameters are recommended for balanced quality and efficiency:  
    - **Number of Iterations:** 1000 (for quick tests), 30000 (for final renders).  
    - **Downscale Factor:** 1 (optimal for preserving resolution).  
    - **Spherical Harmonics Degree:** 5 (to balance lighting accuracy and computational load).  

# NerF

## Introduction  
NeRF, or Neural Radiance Fields, is a novel technique introduced for synthesizing photorealistic 3D views of scenes and objects using deep learning. It represents a scene as a continuous volumetric field and generates images by optimizing a neural network that maps 3D coordinates and viewing directions to RGB colors and densities.  

Unlike traditional approaches that rely on meshes or point clouds, NeRF models a scene using a **continuous representation**. This allows it to produce high-quality views from arbitrary camera angles, making it particularly useful for applications such as:  
- **Novel view synthesis**  
- **Scene reconstruction**  
- **Virtual reality (VR) and augmented reality (AR)**  

NeRF works efficiently by leveraging volumetric rendering and coordinate-based neural networks to produce realistic results with only a small set of input images.


### Mathematical Framework  

NeRF models a scene as a **5D function** $ F $, parameterized by a neural network, which maps the spatial position $ \mathbf{x} = (x, y, z) $ and viewing direction $ \mathbf{d} = (\theta, \phi) $ to the color $ \mathbf{c} = (r, g, b) $ and volume density $ \sigma $:  

$$
F: (\mathbf{x}, \mathbf{d}) \rightarrow (\mathbf{c}, \sigma)
$$

Where:  
- $ \mathbf{x} \in \mathbb{R}^3 $ is the 3D spatial location.  
- $ \mathbf{d} \in \mathbb{R}^2 $ represents the 2D viewing direction.  
- $ \mathbf{c} \in \mathbb{R}^3 $ is the emitted RGB color.  
- $ \sigma \in \mathbb{R} $ is the volume density (how much light is absorbed at position $ \mathbf{x} $).

### Volume Rendering  
The output color of a ray $ \mathbf{r}(t) $, parameterized as:  

$$
\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}, \quad t \in [t_n, t_f]
$$

is obtained by integrating the color and density values along the ray:  

$$
\mathbf{C}(\mathbf{r}) = \int_{t_n}^{t_f} T(t) \sigma(\mathbf{r}(t)) \mathbf{c}(\mathbf{r}(t), \mathbf{d}) \, dt
$$

where $ T(t) $ is the accumulated transmittance (probability that the ray travels from $ t_n $ to $ t $ without being absorbed):  

$$
T(t) = \exp\left( -\int_{t_n}^{t} \sigma(\mathbf{r}(s)) \, ds \right)
$$

### Discretization for Neural Networks
In practice, the integral is approximated using numerical quadrature by sampling $ N $ points along the ray:  

$$
\mathbf{C}(\mathbf{r}) \approx \sum_{i=1}^N T_i \left( 1 - \exp(-\sigma_i \delta_i) \right) \mathbf{c}_i
$$

where:  
- $ \delta_i $ is the distance between consecutive sample points.  
- $ T_i $ is the transmittance at the $ i $-th point, computed as the product of previous densities.  

NeRF trains a deep fully connected neural network (MLP) to approximate the function $ F $ by minimizing the difference between rendered views and the ground-truth input images using a **photometric loss**:  

$$
\mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}} \left\| \mathbf{C}(\mathbf{r}) - \mathbf{\hat{C}}(\mathbf{r}) \right\|_2^2
$$

where $ \mathbf{\hat{C}}(\mathbf{r}) $ is the ground-truth color for the ray $ \mathbf{r} $.

## NerF Rendering Results


### Experimental Setup 
The experiments were conducted using a **custom implementation of NeRF** coded from scratch. The model was trained on an **RTX 3060 GPU**, ensuring efficient training and rendering performance.  

#### Input Requirements
- Images: A sparse set of 2D images of the scene captured from various viewpoints.  
- Camera Poses The camera intrinsics and extrinsics (position and orientation) corresponding to each input image.  

#### Output  
- The trained NeRF model parameters represent the volumetric scene representation.  
- When a **new camera pose** is provided as input, the model generates a **novel view** (new 2D image) of the scene corresponding to the given pose.  


### Limitations and Challenges
Despite the promising potential of NeRF for novel view synthesis and 3D model generation, the following limitations were encountered during the experimental process:  

- **High Training Time:** Training NeRF models requires significant computational time, especially for achieving high-quality results. Due to resource constraints and time limitations, we were unable to perform multiple iterations or fine-tuning to diagnose and address potential issues.  
- **Limited Experiments:** The high computational cost restricted the number of experiments presented in this report. As a result, only textbook example of fox dataset is properly compared between both the methods. 
- **Resource Constraints:** The experiments were conducted on an RTX 3060 GPU. While capable, the GPU’s memory and processing power limited the scale of the training runs, preventing further optimizations or testing on larger, more complex datasets.  


### Experiments Performed

#### Ganesha
- **Setup:**  
   - The dataset consisted of Ganesha statue images with camera poses generated using **OpenSfM**.  
   - The images were captured from a sparse set of viewpoints, providing limited coverage of the object.  
- **Training Details:**  
   - The model was trained for **5 hours** on an **RTX 3060 GPU**.  
   - Due to time constraints, no additional refinements or fine-tuning were performed.  
- **Output:**  
   - The trained model was rendered, and mesh extraction was performed to generate a 3D model.  
- **Observations:**  
   - The sparse viewpoints resulted in incomplete coverage of the object.  
   - Novel views generated from unexplored angles appeared distorted or "gibberish," indicating that insufficient input data led to poor generalization. 

![](images/ganesha_mesh.jpg) 

#### Fox 
- **Setup:**  
   - The dataset consisted of Fox images captured from multiple viewpoints, with camera poses generated using **OpenSfM**.  
   - Unlike the Ganesha dataset, the images covered the object from **all possible angles**.  
- **Training Details:**  
   - The model was trained for **2 hours** on an **RTX 3060 GPU**.  
   - The reduced training time was sufficient due to the higher quality and completeness of the input data.  
- **Output:**  
   - The rendered output was processed to extract **3D meshes**, resulting in a visually appealing 3D model.  
- **Observations:**  
   - The comprehensive input coverage ensured that the model could generate accurate novel views from all angles.  
   - The resulting 3D model, post mesh extraction, was highly detailed and closely resembled the original object.  
![](images/fox_1.jpg)
![](images/fox_mesh.jpg)

### NeRF: Observations
From the experiments performed, the following key observations were made:  

- **Impact of Viewpoint Coverage:**  
   - In the **Ganesha** experiment, the sparse coverage of viewpoints led to incomplete training data. As a result, novel views generated from unexplored angles appeared noisy and unreliable.
   - In contrast, the **Fox** experiment demonstrated that capturing more images and from **all possible angles** significantly improved the quality of the rendered views and the extracted 3D mesh.  

- **Training Time vs. Quality:**  
   - Even with shorter training times, the **Fox** dataset produced better results due to its comprehensive input coverage. This suggests that dataset quality and completeness can sometimes outweigh the need for extended training durations.  
   - For more complex objects, longer training and fine-tuning would likely be required to achieve high-quality results.  

- **3D Mesh Extraction:**  
   - Mesh extraction from NeRF outputs was more successful for the **Fox** experiment, resulting in a clean and visually accurate 3D model. The Ganesha model, however, suffered from artifacts and distortions due to incomplete training data.  


This analysis highlights the critical role of input coverage and training time in determining the success of NeRF-based scene reconstruction. Future work could explore optimizing the training pipeline and addressing the limitations to achieve more consistent and high-quality results.  

# NeRF vs Gaussian Splatting

Since there was only one common object in both NeRF and Gaussian Splatting, we compare both these methods against each other in this section.

## Observed Differences/Findings
![Fig 5](images/fox_1.jpg)
*NeRF novel view of fox*
![Fig 6](images/fox_gaussian_splat.jpg)
*Gaussian Splat of fox*


- **Computation and Memory Usage**: NeRF is computationally intensive, requiring 1.5 hours to train one epoch on the fox dataset, while Gaussian Splatting is more resource-efficient, converging in just 21 minutes on the same hardware.

- **View Synthesis and Novel View Generation**: NeRF generates higher visual quality and more accurate novel views, as seen in the clearer fox images compared to Gaussian Splatting.

- **Generalization**: NeRF requires a larger dataset, like the fox dataset, to generalize effectively. In contrast, Gaussian Splatting performs well even with fewer images, such as the 39 images in the Ganesha dataset.

- **Light Transport and Realism**: NeRF struggled with the Ganesha dataset due to limited resources and VRAM, but it would theoretically handle lighting effects better. Gaussian Splatting fails to capture lighting nuances well, as seen with reflections in the Ganesha model, where the splat treats them as part of the model rather than light effects.
![](images/visible_traces.jpg)
*Visible traces of "lighting effect" on the splat*

- **Scene Representation**: NeRF uses a continuous volumetric representation within a neural network, while Gaussian Splatting uses discrete 3D Gaussians with attributes like color, opacity, and size, leading to different logistical challenges and rendering approaches.


# Conclusion
In this exploration of 3D rendering techniques, we examined several processes that work together to create detailed, photorealistic visual representations. Here is a quick summary of the above report:

1. The process of **3D Point Cloud Generation** forms the foundation of 3D rendering by converting 2D images into spatial representations, crucial for further rendering techniques.

2. **NeRF (Neural Radiance Fields)** excels at generating high-quality renderings by modeling volumetric densities and light interactions, making it ideal for applications like virtual reality and gaming.

3. **Gaussian Splatting** offers an alternative 3D rendering method using discrete 3D Gaussians, which provides smooth transitions and handles complex geometries and occlusions effectively.

4. **NeRF** is computationally demanding, requiring significant processing power and time to generate high-quality results, such as taking 1.5 hours for one epoch on the fox dataset.

5. **Gaussian Splatting** is more resource-efficient, achieving convergence in just 21 minutes for the same hardware and scene, making it better suited for real-time applications.

6. **NeRF** produces superior visual quality and more accurate novel views compared to Gaussian Splatting, making it more effective for generating high-fidelity renderings.

7. **NeRF** requires a large dataset, such as the fox dataset, to generalize effectively, whereas **Gaussian Splatting** can perform well with fewer images, as demonstrated with the 39-image Ganesha dataset.

8. **NeRF** handles lighting effects better due to its ray-based rendering method, although it struggled with the Ganesha dataset due to limited resources and VRAM.

9. **Gaussian Splatting** does not capture complex lighting effects well, as seen in the Ganesha model, where reflections are treated as part of the model rather than true lighting effects.

10. The choice between **NeRF** and **Gaussian Splatting** depends on the balance between rendering quality, computational efficiency, and the size of the dataset, with NeRF being suitable for high-quality rendering and Gaussian Splatting excelling in faster, more resource-efficient scenarios.






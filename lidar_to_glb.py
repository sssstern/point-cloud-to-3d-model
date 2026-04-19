import open3d as o3d
import numpy as np
import laspy
import time  

def reconstruct_drone_timed(input_las, output_glb):
    start_total = time.time()

    print("Загрузка данных...")
    las = laspy.read(input_las)
    points = np.vstack((las.x, las.y, las.z)).transpose()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)


    start_algorithm = time.time()

    distances = pcd.compute_nearest_neighbor_distance()
    avg_dist = np.mean(distances)
    alpha = avg_dist * 6.0 
    
    print(f"Запуск Alpha Shapes (alpha={alpha:.4f})...")

    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)

 
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh = mesh.filter_smooth_taubin(number_of_iterations=5)
    mesh.compute_vertex_normals()

    end_algorithm = time.time() 


    print(f"Сохранение в {output_glb}...")
    o3d.io.write_triangle_mesh(output_glb, mesh)
    
    end_total = time.time() 


    algorithm_time = end_algorithm - start_algorithm
    total_time = end_total - start_total
    
    print("\n" + "="*30)
    print(f"ПРОИЗВОДИТЕЛЬНОСТЬ:")
    print(f"Количество точек в обработке: {len(pcd.points)}")
    print(f"Время работы алгоритма: {algorithm_time:.4f} сек.")
    print(f"Общее время исполнения: {total_time:.4f} сек.")
    print("="*30)

reconstruct_drone_timed("Lidar.las", "drone.glb")
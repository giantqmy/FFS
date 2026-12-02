import open3d as o3d
import numpy as np


def load_bin_pointcloud(file_path):
    """
    加载 .bin 格式的点云文件
    假设格式为 float32，每个点包含 [x, y, z, intensity] (4个float，16字节)
    如果你的bin文件格式不同（比如只有xyz），请调整下面的 dtype 和 reshape
    """
    points = np.fromfile(file_path, dtype=np.float32)

    if points.size % 4 == 0:
        points = points.reshape(-1, 4)  # x, y, z, intensity
        xyz = points[:, :3]
    elif points.size % 3 == 0:
        points = points.reshape(-1, 3)  # x, y, z
        xyz = points
    else:
        raise ValueError(f"无法推断点云格式，数据长度: {points.size}")

    print(f"点云加载完成，共 {xyz.shape[0]} 个点")
    return xyz


def pick_and_show_depth(points):
    """
    点击点云上的一个点，输出该点在 LiDAR 坐标系下的深度值。
    LiDAR 坐标系：X 朝前（光轴方向），Y 朝左，Z 朝上。
    深度 = X 分量（沿光轴/正前方的距离）。
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    vis = o3d.visualization.VisualizerWithVertexSelection()
    vis.create_window(window_name="Shift+左键点击选点，关闭窗口后输出LiDAR深度(X)", width=1280, height=720)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.point_size = 2.0
    opt.background_color = np.asarray([0, 0, 0])

    print("\n" + "=" * 60)
    print("操作说明：")
    print("  1. 按住 Shift + 左键点击，选中所要测量的点（选中点会变红）")
    print("  2. 选好后直接关闭窗口")
    print("  3. 程序会自动输出该点在 LiDAR 坐标系下的深度值 (X 分量)")
    print("=" * 60 + "\n")

    vis.run()
    picked = vis.get_picked_points()
    vis.destroy_window()

    if len(picked) < 1:
        print("没有选中任何点，请重新运行并选择点。")
        return

    # 取最后选中的那个点
    p = np.asarray(picked[-1].coord)
    x, y, z = p[0], p[1], p[2]

    print("\n" + "-" * 60)
    print(f"选中点坐标 (LiDAR): X={x:.6f}, Y={y:.6f}, Z={z:.6f}")
    print(f"LiDAR 深度值 (沿光轴 X 方向): {x:.6f}")
    print("-" * 60)


if __name__ == "__main__":
    # ========== 配置路径 ==========
    bin_file = r"I:\KEDADATA\data3\pcl\2000-01-01-12-22-40_737.bin"

    # 加载点云
    xyz = load_bin_pointcloud(bin_file)

    # 启动交互式单点 LiDAR 深度显示
    pick_and_show_depth(xyz)
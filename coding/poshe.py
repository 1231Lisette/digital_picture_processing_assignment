import cv2
import numpy as np
import math

def histogram_equalization(src):
    """
    直方图均衡化函数
    :param src: 输入图像
    :return: 均衡化后的图像
    """
    dst = src.copy()
    nr, nc = src.shape[:2]
    pixnum = nr * nc
    
    if len(src.shape) == 2:  # 灰度图
        # 统计直方图
        gray = np.zeros(256, dtype=np.int32)
        for i in range(nr):
            for j in range(nc):
                gray[src[i, j]] += 1
        
        # 计算查找表
        LUT = np.zeros(256, dtype=np.int32)
        sum_val = 0
        for k in range(256):
            sum_val += gray[k]
            LUT[k] = int(255 * sum_val / pixnum)
        
        # 灰度变换，查找映射
        for i in range(nr):
            for j in range(nc):
                dst[i, j] = LUT[src[i, j]]
    
    else:  # 彩色图
        # 统计直方图
        B = np.zeros(256, dtype=np.int32)
        G = np.zeros(256, dtype=np.int32)
        R = np.zeros(256, dtype=np.int32)
        
        for i in range(nr):
            for j in range(nc):
                B[src[i, j, 0]] += 1
                G[src[i, j, 1]] += 1
                R[src[i, j, 2]] += 1
        
        # 计算查找表
        LUT_B = np.zeros(256, dtype=np.int32)
        LUT_G = np.zeros(256, dtype=np.int32)
        LUT_R = np.zeros(256, dtype=np.int32)
        
        sum_B = sum_G = sum_R = 0
        for k in range(256):
            sum_B += B[k]
            sum_G += G[k]
            sum_R += R[k]
            LUT_B[k] = int(255 * sum_B / pixnum)
            LUT_G[k] = int(255 * sum_G / pixnum)
            LUT_R[k] = int(255 * sum_R / pixnum)
        
        # 灰度变换
        for i in range(nr):
            for j in range(nc):
                dst[i, j, 0] = LUT_B[src[i, j, 0]]
                dst[i, j, 1] = LUT_G[src[i, j, 1]]
                dst[i, j, 2] = LUT_R[src[i, j, 2]]
    
    return dst


def BERF(src, dst, step_r, step_c, step_levels, large_dir):
    """
    边界效应消除滤波器(Boundary Effect Removal Filter)
    :param src: 原始图像
    :param dst: 待处理图像
    :param step_r: 窗口垂直移动步长
    :param step_c: 窗口水平移动步长
    :param step_levels: 灰度级数变化的步长
    :param large_dir: 最大灰度差异
    """
    # 处理窗口垂直边界(横向边界)
    i = 0
    while i < dst.shape[0]:
        for j in range(dst.shape[1]):
            if i - 1 >= 0 and i + 1 <= dst.shape[0] - 1:
                # 边缘效应检测
                dfacter_newsrc = abs(int(src[i, j]) - int(src[i+1, j])) + abs(int(src[i, j]) - int(src[i-1, j]))
                dfacter_dst = abs(int(dst[i, j]) - int(dst[i+1, j])) + abs(int(dst[i, j]) - int(dst[i-1, j]))
                
                if dfacter_dst - dfacter_newsrc > step_levels:
                    # 存在边缘效应，执行BERF
                    b = 0
                    ave_bound = int((int(dst[i-1, j]) + int(dst[i+1, j])) / 2)
                    dst[i, j] = ave_bound
                    
                    if dst[i-1, j] > dst[i+1, j]:  # 垂直窗口边界，向上递增规则
                        if i - 2 - b >= 0:
                            pixel_present_add = int(dst[i-1-b, j])
                            pixel_next_add = int(dst[i-2-b, j])
                            pixel_present_add = ave_bound + step_levels
                            
                            while (i - 2 - b >= 0 and 
                                   pixel_next_add - pixel_present_add >= step_levels and 
                                   pixel_next_add - pixel_present_add <= large_dir):
                                pixel_next_add = pixel_present_add + step_levels
                                b += 1
                                if i - 2 - b >= 0:
                                    pixel_present_add = int(dst[i-1-b, j])
                                    pixel_next_add = int(dst[i-2-b, j])
                        
                        # 向下递减规则
                        b = 0
                        if i + 2 + b < dst.shape[0]:
                            pixel_present_dec = int(dst[i+1+b, j])
                            pixel_next_dec = int(dst[i+2+b, j])
                            pixel_present_dec = ave_bound - step_levels
                            
                            while (i + 2 + b < dst.shape[0] and 
                                   pixel_present_dec - pixel_next_dec >= step_levels and 
                                   pixel_present_dec - pixel_next_dec <= large_dir):
                                pixel_next_dec = pixel_present_dec - step_levels
                                b += 1
                                if i + 2 + b < dst.shape[0]:
                                    pixel_present_dec = int(dst[i+1+b, j])
                                    pixel_next_dec = int(dst[i+2+b, j])
                    
                    elif dst[i-1, j] < dst[i+1, j]:  # 向下递增规则
                        if i + 2 + b < dst.shape[0]:
                            pixel_present_add = int(dst[i+1+b, j])
                            pixel_next_add = int(dst[i+2+b, j])
                            pixel_present_add = ave_bound + step_levels
                            
                            while (i + 2 + b < dst.shape[0] and 
                                   pixel_next_add - pixel_present_add >= step_levels and 
                                   pixel_next_add - pixel_present_add <= large_dir):
                                pixel_next_add = pixel_present_add + step_levels
                                b += 1
                                if i + 2 + b < dst.shape[0]:
                                    pixel_present_add = int(dst[i+1+b, j])
                                    pixel_next_add = int(dst[i+2+b, j])
                        
                        # 向上递减规则
                        b = 0
                        if i - 2 - b >= 0:
                            pixel_present_dec = int(dst[i-1-b, j])
                            pixel_next_dec = int(dst[i-2-b, j])
                            pixel_present_dec = ave_bound - step_levels
                            
                            while (i - 2 - b >= 0 and 
                                   pixel_present_dec - pixel_next_dec >= step_levels and 
                                   pixel_present_dec - pixel_next_dec <= large_dir):
                                pixel_next_dec = pixel_present_dec - step_levels
                                b += 1
                                if i - 2 - b >= 0:
                                    pixel_present_dec = int(dst[i-1-b, j])
                                    pixel_next_dec = int(dst[i-2-b, j])
        i += step_r
    
    # 处理窗口水平边界(纵向边界)
    j = 0
    while j < dst.shape[1]:
        for i in range(dst.shape[0]):
            if j - 1 >= 0 and j + 1 <= dst.shape[1] - 1:
                # 边缘效应检测
                dfacter_newsrc = abs(int(src[i, j]) - int(src[i, j+1])) + abs(int(src[i, j]) - int(src[i, j-1]))
                dfacter_dst = abs(int(dst[i, j]) - int(dst[i, j+1])) + abs(int(dst[i, j]) - int(dst[i, j-1]))
                
                if dfacter_dst - dfacter_newsrc > step_levels:
                    # 存在边缘效应，执行BERF
                    b = 0
                    ave_bound = int((int(dst[i, j-1]) + int(dst[i, j+1])) / 2)
                    dst[i, j] = ave_bound
                    
                    if dst[i, j-1] > dst[i, j+1]:  # 向左递增规则
                        if j - 2 - b >= 0:
                            pixel_present_add = int(dst[i, j-1-b])
                            pixel_next_add = int(dst[i, j-2-b])
                            pixel_present_add = ave_bound + step_levels
                            
                            while (j - 2 - b >= 0 and 
                                   pixel_next_add - pixel_present_add >= step_levels and 
                                   pixel_next_add - pixel_present_add <= large_dir):
                                pixel_next_add = pixel_present_add + step_levels
                                b += 1
                                if j - 2 - b >= 0:
                                    pixel_present_add = int(dst[i, j-1-b])
                                    pixel_next_add = int(dst[i, j-2-b])
                        
                        # 向右递减规则
                        b = 0
                        if j + 2 + b < dst.shape[1]:
                            pixel_present_dec = int(dst[i, j+1+b])
                            pixel_next_dec = int(dst[i, j+2+b])
                            pixel_present_dec = ave_bound - step_levels
                            
                            while (j + 2 + b < dst.shape[1] and 
                                   pixel_present_dec - pixel_next_dec >= step_levels and 
                                   pixel_present_dec - pixel_next_dec <= large_dir):
                                pixel_next_dec = pixel_present_dec - step_levels
                                b += 1
                                if j + 2 + b < dst.shape[1]:
                                    pixel_present_dec = int(dst[i, j+1+b])
                                    pixel_next_dec = int(dst[i, j+2+b])
                    
                    elif dst[i, j-1] < dst[i, j+1]:  # 向右递增规则
                        if j + 2 + b < dst.shape[1]:
                            pixel_present_add = int(dst[i, j+1+b])
                            pixel_next_add = int(dst[i, j+2+b])
                            pixel_present_add = ave_bound + step_levels
                            
                            while (j + 2 + b < dst.shape[1] and 
                                   pixel_next_add - pixel_present_add >= step_levels and 
                                   pixel_next_add - pixel_present_add <= large_dir):
                                pixel_next_add = pixel_present_add + step_levels
                                b += 1
                                if j + 2 + b < dst.shape[1]:
                                    pixel_present_add = int(dst[i, j+1+b])
                                    pixel_next_add = int(dst[i, j+2+b])
                        
                        # 向左递减规则
                        b = 0
                        if j - 2 - b >= 0:
                            pixel_present_dec = int(dst[i, j-1-b])
                            pixel_next_dec = int(dst[i, j-2-b])
                            pixel_present_dec = ave_bound - step_levels
                            
                            while (j - 2 - b >= 0 and 
                                   pixel_present_dec - pixel_next_dec >= step_levels and 
                                   pixel_present_dec - pixel_next_dec <= large_dir):
                                pixel_next_dec = pixel_present_dec - step_levels
                                b += 1
                                if j - 2 - b >= 0:
                                    pixel_present_dec = int(dst[i, j-1-b])
                                    pixel_next_dec = int(dst[i, j-2-b])
        j += step_c


def poshe(src, s, k):
    """
    POSHE算法主函数
    :param src: 输入图像
    :param s: 子块尺寸=原图尺寸/s (2的倍数)
    :param k: 子块移动步长=子块尺寸/k (2的倍数)
    :return: dst - 输出图像, newsrc_draw - 带子块划分的图像
    """
    nr, nc = src.shape[:2]
    
    # 边界填充
    newnr = math.ceil(nr / s / k) * s * k
    newnc = math.ceil(nc / s / k) * s * k
    newsrc = cv2.copyMakeBorder(src, 0, newnr - nr, 0, newnc - nc, cv2.BORDER_REFLECT)
    
    # 使用16位存储，避免累加溢出
    dst = np.zeros((newnr, newnc), dtype=np.uint16)
    
    # 计算子块大小和移动步长
    sub_block_r = int(newnr / s)  # 子块高度
    sub_block_c = int(newnc / s)  # 子块宽度
    step_r = int(sub_block_r / k)  # 垂直移动步长
    step_c = int(sub_block_c / k)  # 水平移动步长
    
    # 频率计数矩阵
    HE_frequency = np.zeros((newnr, newnc), dtype=np.uint16)
    
    # 用于绘制子块的图像
    newsrc_draw = newsrc.copy()
    
    # 滑动窗口处理
    sub_block_x = 0
    while sub_block_x <= newnr - sub_block_r:
        sub_block_y = 0
        while sub_block_y <= newnc - sub_block_c:
            # 提取子块
            sub_block = newsrc[sub_block_x:sub_block_x+sub_block_r, 
                              sub_block_y:sub_block_y+sub_block_c]
            
            # 对子块进行直方图均衡化
            sub_block_HE = histogram_equalization(sub_block)
            
            # 绘制子块边界
            cv2.rectangle(newsrc_draw, 
                         (sub_block_y, sub_block_x), 
                         (sub_block_y+sub_block_c, sub_block_x+sub_block_r), 
                         (0, 0, 0), 1)
            
            # 累加均衡化结果
            for i in range(sub_block_r):
                for j in range(sub_block_c):
                    dst[sub_block_x+i, sub_block_y+j] += sub_block_HE[i, j]
                    HE_frequency[sub_block_x+i, sub_block_y+j] += 1
            
            sub_block_y += step_c
        sub_block_x += step_r
    
    # 计算平均值
    for i in range(dst.shape[0]):
        for j in range(dst.shape[1]):
            if HE_frequency[i, j] > 0:
                dst[i, j] = dst[i, j] // HE_frequency[i, j]
    
    # 转换为8位图像
    dst = dst.astype(np.uint8)
    
    # 应用BERF滤波器消除边界效应
    step_levels = 2
    large_dir = 40
    BERF(newsrc, dst, step_r, step_c, step_levels, large_dir)
    
    # 裁剪回原始尺寸
    dst = dst[0:nr, 0:nc]
    
    return dst, newsrc_draw


# 主程序
if __name__ == "__main__":
    # 读取图像
    src = cv2.imread("3.png")
    if src is None:
        print("无法读取图像！")
        exit()
    
    # 转换为灰度图
    src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    
    # 执行POSHE算法
    dst, newsrc_draw = poshe(src, s=2, k=16)
    
    # 显示结果
    cv2.imshow("src", src)
    cv2.imshow("newsrc_draw", newsrc_draw)
    cv2.imshow("dst", dst)
    
    # 保存结果
    cv2.imwrite("result_poshe.jpg", dst)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()
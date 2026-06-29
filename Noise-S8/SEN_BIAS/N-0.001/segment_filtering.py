#!/usr/bin/env python
# coding: utf-8

# uninstall tensorflow 2.x on Google Colab
# %tensorflow_version 2.x
# !pip uninstall -y tensorflow
# !pip install tensorflow-gpu==1.14.0

import numpy as np
import pandas as pd
import tensorflow as tf
import time
import os
import random
import math

tf.__version__ # tensorflow 1.4

# PhysicsInformedNN class
class PhysicsInformedNN:
    # Initialize the class
    def __init__(self, t, z, theta, layers_psi, layers_theta, layers_K):
        """
        t: time training data
        z: space training data
        theta: water content training data
        layers_psi: nueral networks structure for capillary potential (ex. [2,20,20,1])
        layers_theta: nueral networks structure for water content (ex. [1,20,1])
        layers_K: nueral networks structure for hydraulic conductivity (ex. [1,20,1])
        """


        # 在 PhysicsInformedNN 类的 __init__ 方法中
        self.theta_r = tf.constant(0.078, dtype=tf.float32)
        self.theta_s = tf.constant(0.43, dtype=tf.float32)
        self.alpha_vg = tf.constant(0.036, dtype=tf.float32)
        self.n2 = tf.constant(1.56, dtype=tf.float32)
        self.m = 1.0 - 1.0 / self.n2
        self.Ks = tf.constant(24.96, dtype=tf.float32)
        self.l = tf.constant(0.5, dtype=tf.float32)



        # Training data for system identification

        self.t= t
        self.z = z
        self.theta = theta
        self.filteringLower = 0.0
        self.filteringUpper = 1.0

        # the structure of the three neural networks

        self.layers_psi = layers_psi
        # self.layers_theta = layers_theta
        # self.layers_K = layers_K

        # initialize NNs for the PINNs with monotonicity constraints
        self.weights_psi, self.biases_psi = self.initialize_NN(layers_psi)
        # self.weights_theta, self.biases_theta = self.initialize_MNN(layers_theta)
        # self.weights_K, self.biases_K = self.initialize_MNN(layers_K)

        
        layers_alpha = np.concatenate([[1], 20*np.ones(1), [1]]).astype(int).tolist()

        # layers_bz = np.concatenate([[1], 20*np.ones(1), [1]]).astype(int).tolist()

        # 初始化 α(h) 和 b(z) 的权重
        # alpha 需要满足 0-1 限制，bz 需要满足非负性
        self.weights_alpha, self.biases_alpha = self.initialize_NN(layers_alpha)
        # self.weights_bz, self.biases_bz = self.initialize_NN(layers_bz)

        # 定义待训练参数 Tp (强制为正数)
        self.log_Tp = tf.Variable(tf.constant(-5.0, dtype=tf.float32), name="log_Tp")
        self.Tp = tf.exp(self.log_Tp)

        # initialize NNs for the PINNs without monotonicity constraints
        self.weights_psi, self.biases_psi = self.initialize_NN(layers_psi)

        # tf session
        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True,
                                                     log_device_placement=True))

        # tf placeholder

        self.z_tf = tf.placeholder(tf.float32, shape = [None, self.z.shape[1]])
        self.t_tf = tf.placeholder(tf.float32, shape = [None, self.t.shape[1]])
        self.theta_tf = tf.placeholder(tf.float32, shape = [None, self.theta.shape[1]])
        self.psi_tf = tf.placeholder(tf.float32, shape = [None, self.theta.shape[1]])  # this is for lookup table
        self.psi_tf2 = tf.placeholder(tf.float32, shape = [None, self.theta.shape[1]])

        # prediction from PINNs
        self.theta_pred, self.psi_pred, self.K_pred, self.f_pred, self.theta_t_pred, self.psi_z_pred, self.psi_zz_pred, self.K_z_pred, self.S_pred = self.net(self.t_tf, self.z_tf)

        # lookup table from PINNs
        tf.log_h = tf.math.log(-self.psi_tf)
        self.WRC_theta = self.net_theta(-tf.log_h)
        self.HCF_K = self.net_K(-tf.log_h)
        self.alpha_pred = self.net_alpha(-self.psi_tf, self.weights_alpha, self.biases_alpha)

        self.psi_tf2 = -self.net_h(self.theta_tf)



        if self.filteringLower < 1.0:
            self.filteringLower = 1.0

        # ====== 修复：将上下限改为占位符 ======
        self.lower_tf = tf.placeholder(tf.float32, shape=[])
        self.upper_tf = tf.placeholder(tf.float32, shape=[])

        # 建议：如果阶段 3 的区间达到 15000，100 个点太稀疏了，可能会漏掉震荡，建议增加采样点到 1000
        alpha_check_points = tf.linspace(self.lower_tf, self.upper_tf, 1000)
        alpha_check_points = tf.reshape(alpha_check_points, [-1, 1])

        # 2. 计算 alpha 预测值
        alpha_check_pred = self.net_alpha(alpha_check_points, self.weights_alpha, self.biases_alpha)

        # 3. 计算一阶导数
        d_alpha_d_point = tf.gradients(alpha_check_pred, alpha_check_points)[0]
        
        # ==================== 新增：利用 tf.cond 实现动态约束 ====================
        
        # 分支 A：阶段 1 的 Loss -> 严格单调增 (d_alpha / dh >= 0)
        def stage_1_loss():
            return tf.reduce_sum(tf.square(tf.nn.relu(-d_alpha_d_point)))

        # 分支 B：后续阶段的 Loss -> 保持无震荡 (使用你最初的 Total Variation 逻辑)
        def later_stages_loss():
            total_variation = tf.reduce_sum(tf.abs(d_alpha_d_point))
            net_change = tf.abs(tf.reduce_sum(d_alpha_d_point))
            return total_variation - net_change

        # 避坑技巧：由于 lower_tf 里的 0.1 在 float32 下可能会变成 0.10000000149，
        # 直接用 tf.equal 判断极易失效。因为你的 filtering 分段是 0.1, 100, 1000，
        # 所以直接用 tf.less 判断是否小于 1.0 是最安全、绝对不会出错的做法。
        is_stage_1 = tf.less(self.lower_tf, 1.0) 

        # 使用 tf.cond 动态切换 loss_alpha 的计算逻辑
        self.loss_alpha = tf.cond(is_stage_1, stage_1_loss, later_stages_loss)
        # =========================================================================

        # 计算其他的物理和数据 Loss
        self.loss_psi = tf.reduce_sum(tf.square(self.psi_tf2 - self.psi_pred))
        self.loss_f = tf.reduce_sum(tf.square(self.f_pred))
        
        # 4. 整合到总 loss 中
        lambda_mono = 5000.0
        self.loss = self.loss_psi + self.loss_f * 50000 + lambda_mono * self.loss_alpha

        # loss for identification
        # self.loss = tf.reduce_sum(tf.square(self.theta_tf - self.theta_pred)) + tf.reduce_sum(tf.square(self.f_pred))

        # Optimizer for identification
        # L-BFGS-B method
        self.optimizer = tf.contrib.opt.ScipyOptimizerInterface(self.loss,
                                                        method = 'L-BFGS-B',
                                                        options = {'maxiter': 50000,
                                                                   'maxfun': 50000,
                                                                   'maxcor': 50,
                                                                   'maxls': 50,
                                                                   'ftol' : 1.0 * np.finfo(float).eps})

        # Adam method
        self.optimizer_Adam = tf.train.AdamOptimizer()
        self.train_op_Adam = self.optimizer_Adam.minimize(self.loss)

        init = tf.global_variables_initializer()
        self.sess.run(init)

        # tf.saver
        self.saver = tf.train.Saver()

    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = np.sqrt(2/(in_dim + out_dim))
        return tf.Variable(tf.random.truncated_normal([in_dim, out_dim], stddev = xavier_stddev), dtype = tf.float32)

    def initialize_NN(self, layers): # stndard neural network
        weights = []
        biases = []
        num_layers = len(layers)
        for l in range(0, num_layers-1):
            W = self.xavier_init(size = [layers[l],layers[l+1]])
            b = tf.Variable(tf.zeros([1, layers[l+1]], dtype = tf.float32), dtype = tf.float32)
            weights.append(W)
            biases.append(b)
        return weights, biases

    def initialize_MNN(self, layers): # monotonic neural network
        weights = []
        biases = []
        num_layers = len(layers)
        for l in range(0, num_layers-1):
            W = self.xavier_init(size = [layers[l],layers[l+1]])
            W2 = W**2
            b = tf.Variable(tf.zeros([1, layers[l+1]], dtype = tf.float32), dtype = tf.float32)
            weights.append(W2)
            biases.append(b)
        return weights, biases

    def net_psi(self, X, weights, biases): # NN for psi
        num_layers = len(weights) + 1
        H = X
        for l in range(0, num_layers-2):
            W = weights[l]
            b = biases[l]
            H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        psi = -tf.exp(Y)  # force psi to be negative
        return psi
    
    def net_theta(self, neg_log_h):
        # 根据 neg_log_h 反推 h = -psi
        h = tf.exp(-neg_log_h)
        
        # 计算有效饱和度 Se = [1 + (alpha * h)^n]^(-m)
        denom = 1.0 + tf.pow(self.alpha_vg * h, self.n2)
        Se = tf.pow(denom, -self.m)
        
        # theta = tr + (ts - tr) * Se
        theta = self.theta_r + (self.theta_s - self.theta_r) * Se
        return theta
    
    def net_h(self, theta):
        # [修改] 强制限制 theta_safe 在安全区间 [theta_r + eps, theta_s - eps]
        eps = 1e-5
        theta_safe = tf.clip_by_value(theta, self.theta_r + eps, self.theta_s - eps)
        
        # 1. 计算有效饱和度 Se
        Se = (theta_safe - self.theta_r) / (self.theta_s - self.theta_r)
        
        # 2. 计算 (Se^(-1/m) - 1)
        # 同样加一个极小的扰动防止 exact 0 被求幂时梯度爆炸
        inner_term = tf.pow(Se, -1.0 / self.m) - 1.0 + eps
        
        # 3. 计算反函数 h
        # 为了绝对安全，确保 inner_term 不为负数
        inner_safe = tf.maximum(inner_term, eps)
        h = (1.0 / self.alpha_vg) * tf.pow(inner_safe, 1.0 / self.n2)
        
        return h

    def net_K(self, neg_log_h):
        # 根据 neg_log_h 反推 h = -psi
        h = tf.exp(-neg_log_h)
        
        # 计算 Se
        denom = 1.0 + tf.pow(self.alpha_vg * h, self.n2)
        Se = tf.pow(denom, -self.m)
        
        # vG-Mualem 公式: K = Ks * Se^l * [1 - (1 - Se^(1/m))^m]^2
        inner = 1.0 - tf.pow(Se, 1.0/self.m)
        K = self.Ks * tf.pow(Se, self.l) * tf.pow(1.0 - tf.pow(inner, self.m), 2.0)
        return K
    

    def net_alpha(self, psi, weights, biases):
    # 输入是毛细势 psi，取对数处理
        H = tf.math.log(psi)
        
        # 遍历隐藏层
        for l in range(len(weights) - 1):
            H = tf.tanh(tf.add(tf.matmul(H, weights[l]), biases[l]))
        
        # 输出层线性变换
        alpha_raw = tf.add(tf.matmul(H, weights[-1]), biases[-1])
        
        # 使用 sigmoid 将输出压缩至 (0, 1) 范围
        return tf.sigmoid(alpha_raw)
    
    def net_bz2(self, z, surface_z=100.0):
        """
        根据坐标 z 返回三角形分布的根系 Beta 值。
        坐标系说明：最底部为 0，向上为正方向。
        
        参数:
        - z: 空间坐标 Tensor
        - surface_z: 地表的 z 坐标值（默认为 100.0）
        
        返回:
        - 距离地表深度 0~50 范围内（即 z 在 50~100 之间）：beta 从 1.0 线性递减到 0.0
        - 距离地表深度 > 50 （即 z <= 50）：beta = 0.0
        """
        # 1. 转换为从地表向下的实际深度 (Depth)
        depth = surface_z - z  
        
        # 2. 计算新的线性递减公式: 1.0 - (1.0 / 50.0) * depth
        # 简化为: 1.0 - 0.02 * depth
        linear_beta = 1.0 - 0.02 * depth
        
        # 3. 使用 tf.maximum 进行截断
        # 当 z < 50 时，depth > 50，linear_beta 会是负数
        # tf.maximum(..., 0.0) 会直接把这些负数抹平为 0.0，形成完美的三角形分布底部
        bz = tf.maximum(linear_beta, 0.0)
        
        return bz

    def net(self, t, z):  # PINNs
        X = tf.concat([t, z],1)
        psi = self.net_psi(X, self.weights_psi, self.biases_psi)

        log_h = tf.math.log(-psi)
        theta = self.net_theta(-log_h)
        K = self.net_K(-log_h)

        # 2. 计算源汇项组件
        # alpha = self.net_alpha(psi)
        # bz = self.net_bz(z)
        # S = alpha * bz * self.Tp  # S(h, z) = alpha(h) * b(z) * Tp

        # alpha = self.net_alpha(-psi, self.weights_alpha, self.biases_alpha)
        # S = alpha * 0.02  # S(h, z) = alpha(h) * b(z) * Tp
        alpha = self.net_alpha(-psi, self.weights_alpha, self.biases_alpha)
        bz = self.net_bz2(z)
        S = alpha * bz
        theta_t = tf.gradients(theta, t)[0]
        psi_z = tf.gradients(psi, z)[0]
        psi_zz = tf.gradients(psi_z, z)[0]
        K_z = tf.gradients(K, z)[0]

        # residual for Richards equation
        f = theta_t - K_z*psi_z- K*psi_zz - K_z + S

        return theta, psi, K, f, theta_t, psi_z, psi_zz, K_z, S

    def train(self, N_iter):
        # ====== 修复：在 feed_dict 中传入当前阶段的上下限 ======
        tf_dict = {
            self.t_tf: self.t, 
            self.z_tf: self.z, 
            self.theta_tf: self.theta,
            self.lower_tf: self.filteringLower,  # 从 python 属性读取最新值
            self.upper_tf: self.filteringUpper
        }

        start_time = time.time()
        self.train_history = []
        # Adam
        for it in range(N_iter):
            self.sess.run(self.train_op_Adam, tf_dict)

            if it % 100 == 0:
                loss_v, lf, lp, la, tp_v = self.sess.run(
                    [self.loss, self.loss_f, self.loss_psi, self.loss_alpha, self.Tp], 
                    tf_dict
                )
                elapsed = time.time() - start_time
                self.train_history.append([it, 'Adam', loss_v, lf, lp, la, tp_v])
                loss_value = self.sess.run(self.loss, tf_dict)
                print('It: %d, Loss: %.3e, Time: %.2f' %(it, loss_value, elapsed))
                start_time = time.time()
        
        # L-BFGS-B
        self.optimizer.minimize(self.sess,
                                feed_dict = tf_dict,
                                fetches = [self.loss, self.loss_f, self.loss_psi, self.loss_alpha, self.Tp],
                                loss_callback = self.callback)

        loss_value = self.sess.run(self.loss, tf_dict)

        # 汇总并返回 DataFrame
        return pd.DataFrame(self.train_history, 
                            columns=['iter', 'optimizer', 'total_loss', 'loss_f', 'loss_psi', 'loss_alpha', 'Tp'])

    def callback(self, loss, lf, lp, la, tp_v):
        # 为 L-BFGS 阶段生成步数记录（由于 Scipy 不直接给 it，这里可以自增或留空）
        # 如果类中有 self.it，可以在这里递增
        if not hasattr(self, 'lbfgs_it'): self.lbfgs_it = 0
        self.lbfgs_it += 1
        
        # 记录时注明 'L-BFGS'
        self.train_history.append([self.lbfgs_it, 'L-BFGS', loss, lf, lp, la, tp_v])
        
        if self.lbfgs_it % 100 == 0:
            print(f'L-BFGS Step: {self.lbfgs_it}, Loss: {loss:.3e}, Tp: {tp_v:.4f}')

    def WRC_HCF(self, psi_star):
        tf_dict = {self.psi_tf: psi_star}

        theta = self.sess.run(self.WRC_theta, tf_dict)
        K = self.sess.run(self.HCF_K, tf_dict)
        return theta, K
    def get_alpha(self, psi_star):
        # 1. 设置推理输入占位符
        psi_inf_tf = tf.placeholder(tf.float32, shape=[None, 1])
        
        # 2. 从当前会话中获取训练好的权重和偏置
        alpha_weights_np, alpha_biases_np = self.sess.run([self.weights_alpha, self.biases_alpha])
        
        # 3. 使用临时会话进行推理，确保计算图的独立性
        with tf.Session() as temp_sess:
            # 将 numpy 数组转换为 tf.constant 以构建推理图
            alpha_weights_inf = [tf.constant(w) for w in alpha_weights_np]
            alpha_biases_inf = [tf.constant(b) for b in alpha_biases_np]
            
            # 4. 构建推理图
            # 注意：这里需要确保你的 net_alpha 支持传入外部权重（如上面的 net_K 逻辑）
            # 如果 net_alpha 固定使用 self.weights_alpha，你可能需要微调 net_alpha 的定义
            alpha_inf_pred = self.net_alpha(psi_inf_tf, alpha_weights_inf, alpha_biases_inf)
            
            # 执行计算
            alpha_val = temp_sess.run(alpha_inf_pred, feed_dict={psi_inf_tf: psi_star})
            
        return alpha_val

    def save_model(self, path):

        save_path = self.saver.restore(self.sess, path)
        print("Model saved in path: %s" % save_path)


    # wight and bias parameters of the NNs
    def PINNs_parameters(self):

        weights_psi_star = self.sess.run(self.weights_psi)
        biases_psi_star = self.sess.run(self.biases_psi)

        weights_theta_star = self.sess.run(self.weights_theta)
        biases_theta_star = self.sess.run(self.biases_theta)

        weights_K_star = self.sess.run(self.weights_K)
        biases_K_star = self.sess.run(self.biases_K)

        return weights_psi_star, biases_psi_star, weights_theta_star, biases_theta_star, weights_K_star, biases_K_star

    def predict(self, t_star, z_star):
        tf_dict = {self.t_tf: t_star, self.z_tf: z_star}

        theta_star = self.sess.run(self.theta_pred, tf_dict)
        psi_star = self.sess.run(self.psi_pred, tf_dict)
        K_star = self.sess.run(self.K_pred, tf_dict)
        f_star = self.sess.run(self.f_pred, tf_dict)
        theta_t_star = self.sess.run(self.theta_t_pred, tf_dict)
        psi_z_star = self.sess.run(self.psi_z_pred, tf_dict)
        psi_zz_star = self.sess.run(self.psi_zz_pred, tf_dict)
        K_z_star = self.sess.run(self.K_z_pred, tf_dict)
        S_star = self.sess.run(self.S_pred, tf_dict)
        flux_star = -K_star*(psi_z_star + 1.0)

        return theta_star, psi_star, K_star, f_star, theta_t_star, psi_z_star, psi_zz_star, K_z_star, flux_star, S_star


# ==========================================
# 1. 动态计算课程学习时间节点的函数
# ==========================================
def calculate_curriculum_ends(df, target_z=98.0):
    """
    根据水头 (head) 的变化阈值和斜率动态计算 curriculum_ends
    """
    # 筛选参考深度 (如 z=98.0) 并按时间排序
    df_filtered = df[df['z'].round(1) == target_z].copy().sort_values('t')
    
    if df_filtered.empty:
        # 找不到则直接报错阻断程序
        raise ValueError(f"Error: 数据集中未找到匹配的深度 (z={target_z})，无法自动划分 curriculum_ends！")

    # 计算变化速率 (一阶导数)
    df_filtered['dt'] = df_filtered['t'].diff()
    df_filtered['dh'] = df_filtered['head'].diff()
    df_filtered['slope'] = (df_filtered['dh'] / df_filtered['dt'].replace(0, np.nan)).abs()

    # 划分区域逻辑
    df_filtered['partition'] = 1 
    df_filtered.loc[(df_filtered['head'] <= -100) & (df_filtered['head'] > -1000), 'partition'] = 2
    df_filtered.loc[df_filtered['head'] <= -1000, 'partition'] = 3
    df_filtered.loc[(df_filtered['head'] <= -1000) & (df_filtered['slope'] < 0.1), 'partition'] = 4

    # 获取进入各分区的最早时间点
    t_p2 = df_filtered[df_filtered['partition'] >= 2]['t'].min()
    t_p3 = df_filtered[df_filtered['partition'] >= 3]['t'].min()
    t_p4 = df_filtered[df_filtered['partition'] == 4]['t'].min()

    t_max = df_filtered['t'].max()

    # 根据你的偏置逻辑计算最终的 Zone 节点
    t_zone1 = t_p2 + 0.5 if pd.notnull(t_p2) else t_max
    t_zone2 = t_p3 + 0.5 if pd.notnull(t_p3) else t_max
    t_zone3 = t_p4 + 10.0 if pd.notnull(t_p4) else t_max

    ends = [round(t_zone1, 2), round(t_zone2, 2), round(t_zone3, 2)]
    print(f"自动划分的 Curriculum Ends: {ends}")
    
    return ends

def generate_custom_array(n, mode="top_dense"):
    result = []
    for i in range(1, n + 1):
        # 将归一化归到 0 到 1 之间（不含0和1）
        t = i / (n + 1)
        
        if mode == "top_dense":
            # 方案一：靠近 100 密集 (y = 100 - 50 * (1-t)^2)
            val = 100 - 50 * ((1 - t) ** 2)
        else:
            # 方案二：靠近 50 密集 (y = 50 + 50 * t^2)
            val = 50 + 50 * (t ** 2)
            
        # 严格向后截断保留一位小数
        truncated_val = math.floor(val * 10) / 10
        result.append(truncated_val)
        
    return result


def main_loop(hydrus, depth_increment, noise, num_layers_psi, num_neurons_psi, num_layers_theta, num_neurons_theta, num_layers_K, num_neurons_K, number_random):
    """
    hydrus: HYDRUS data type ("sandy_loam", "loam", "silt_loam", "sandy_loam2", "loam2", "silt_loam2")
    noise: the standard deviation of noise added to the synthetic data
    depth_increment: 1 or 2 or 3. 1 means every 2 cm, 2, means every 4 cm, 3 ,eams: 6cm, 4 means: 8 cm increment
    num_layers_psi: the number of hidden layers for psi NN
    num_neurons_psi: the number of units for psi NN
    num_layers_theta: the number of hidden layers for theta NN
    num_neurons_theta: the number of units for theta NN
    num_layers_K: the number of hidden layers for K NN
    num_neurons_K: the number of units for K NN
    number_random: random seeds
    """

    # reset the graph and set random seeds
    tf.reset_default_graph()
    tf.set_random_seed(0)
    random.seed(0)
    np.random.seed(0)

    # import HYDRUS_nod data
    # data = pd.read_csv(f"./Node_Inf/{hydrus}_nod.csv")
    data = pd.read_csv(f"./hydrus_output.csv")
    t = data['t'].values[:,None]
    z = data['z'].values[:,None]
    psi = data['head'].values[:,None]
    K = data['K'].values[:,None]
    # C = data['C'].values[:,None]
    theta = data['theta'].values[:,None]
    flux = data['flux'].values[:,None]
    S = data['sink'].values[:,None]

    # raw data
    Z_star = np.hstack((t, z))
    theta_star = theta.flatten()[:,None]
    psi_star = psi.flatten()[:,None]
    K_star = K.flatten()[:,None]
    # C_star = C.flatten()[:,None]
    S_star = S.flatten()[:,None]

    flux_star = flux.flatten()[:,None]

    t_star = Z_star[:,0:1]
    z_star = Z_star[:,1:2]

    # interpolate predicted values (actually, it does not interpolate. The data point are the same as the coordinate.)
    

    # making lists for NN architectures
    layers_psi = np.concatenate([[2], num_neurons_psi*np.ones(num_layers_psi), [1]]).astype(int).tolist()
    layers_theta = np.concatenate([[1], num_neurons_theta*np.ones(num_layers_theta), [1]]).astype(int).tolist()
    layers_K = np.concatenate([[1], num_neurons_K*np.ones(num_layers_K), [1]]).astype(int).tolist()

    fixed_position_full = generate_custom_array(9)

    fixed_position = fixed_position_full[::depth_increment] # change the number of virtual sensors
    print(fixed_position)

    
    tolerance = 0.0002
    fixed_list = []

    for z_val in fixed_position:
        matches = data.index[(np.abs(data['z'] - z_val) <= tolerance)].values
        fixed_list.extend(matches.tolist()) 
    fixed_list = np.array(fixed_list, dtype=int) 

    # adding noise to theta
    
    # 按照实际值比例生成噪声（例如 noise=0.05 代表 5% 的相对噪声）
    noise_matrix = noise * theta_star * np.random.randn(theta_star.shape[0], theta_star.shape[1])
    
    # 将噪声加到真实值上，并强制截断在 0.0 到 0.5 的物理合理范围内
    theta_noise_global = np.clip(theta_star + noise_matrix, 0.0, 0.5)

    # fixed points (dimensionless and raw)
    Z_train = Z_star[fixed_list,:]
    
    # 初始传入 PINN 模型的数据（这里传入带噪数据）
    theta_train = theta_noise_global[fixed_list, :]
    psi_train = psi_star[fixed_list, :]
    K_train = K_star[fixed_list, :]
    S_train = S_star[fixed_list, :]

    # training data
    t_train = Z_train[:, 0:1]
    z_train = Z_train[:, 1:2]

    # random seeds
    tf.reset_default_graph()
    tf.set_random_seed(number_random)
    random.seed(number_random)
    np.random.seed(number_random)

    model = PhysicsInformedNN(t_train, z_train, theta_train, layers_psi, layers_theta, layers_K)

    curriculum_ends = calculate_curriculum_ends(data, target_z=98.0)
    filtering = [[0.1,100],[100,1000],[1000,15000]]

    for step, end_t in enumerate(curriculum_ends):
        print(f"\n==========================================")
        print(f"STAGE {step+1}: Training Range [0.1, {end_t}]")
        print(f"==========================================")

        # 1. 每一轮训练之前调用类内的初始化函数
        # model.reinitialize_psi()
        
        current_stage_mask = (data.loc[fixed_list, 't'] >= 0.1) & (data.loc[fixed_list, 't'] <= end_t)
        actual_indices = fixed_list[current_stage_mask.values]

        # -----------------------------------------------------------
        # 【按阶段提取切片数据】
        # -----------------------------------------------------------
        # 提取时间和深度
        t_train_stage = t_star[actual_indices]
        z_train_stage = z_star[actual_indices]
        
        # 1. 从全局固定的【已加噪且截断】的数据中提取当前阶段的训练数据
        theta_train_stage = theta_noise_global[actual_indices]
        
        # 2. 从【原始干净】数据中提取，用于计算误差
        theta_actual_stage = theta_star[actual_indices]

        # 3. 计算相对误差 (分母加 1e-8 防止除以 0)
        relative_error = np.abs((theta_train_stage - theta_actual_stage) / (theta_actual_stage + 1e-8))

        # --- 导出当前阶段的训练集用于检查 ---
        check_df = pd.DataFrame({
            'index_in_raw': actual_indices,
            't': t_train_stage.flatten(),
            'z': z_train_stage.flatten(),
            'theta_train': theta_train_stage.flatten(),       # 实际喂给模型的带噪脏数据
            'theta_actual': theta_actual_stage.flatten(),     # 真实的干净数据
            'relative_error': relative_error.flatten()        # 相对误差
        })
        
        # 将当前阶段筛选的数据喂给模型
        model.t = t_train_stage
        model.z = z_train_stage
        model.theta = theta_train_stage
        model.filteringLower = filtering[step][0]
        model.filteringUpper = filtering[step][1]
        
        directory = f"./segment_filtering/results_stage_{step+1}_end_{int(end_t)}/"
        if not os.path.exists(directory):
            os.makedirs(directory)

        csv_filename = f"{directory}training_data.csv"
        check_df.to_csv(csv_filename, index=False)


        # 执行你要求的完整训练流程：300,000次 Adam + L-BFGS-B
        # 权重会自动继承自上一个 end_t 的结果
        history_df = model.train(1200000)
        # history_df = model.train(3000)
        # history_df = model.train(40000)
        history_df.to_csv(f"{directory}training_history.csv", index=False)
        # -----------------------------------------------------------
        # 3. 严格按照要求的字段和逻辑进行每阶段保存
        # -----------------------------------------------------------
        

        # 预测全量数据
        theta_p, psi_p, K_p, f_p, tt_p, pz_p, pzz_p, Kz_p, flux_p, S_p = model.predict(t_star, z_star)

        # 保存主数据集
        dataset = pd.DataFrame({
            'z': z_star.flatten(), 't': t_star.flatten(),
            'theta_actual': theta_star.flatten(), 'theta_pred': theta_p.flatten(),
            'psi_actual': psi_star.flatten(), 'psi_pred': psi_p.flatten(),
            'K_actual': K_star.flatten(), 'K_pred': K_p.flatten(),
            'flux_actual': flux_star.flatten(), 'flux_pred': flux_p.flatten(),
            'f_pred': f_p.flatten(), 'theta_t_pred': tt_p.flatten(),
            'psi_z_pred': pz_p.flatten(), 'psi_zz_pred': pzz_p.flatten(),
            'K_z_pred': Kz_p.flatten(), 'S_pred': S_p.flatten(), 'S_actual': S_star.flatten()
        })
        dataset.to_csv(f"{directory}data.csv")

        # 保存 WRC/HCF Lookup Table
        log_h_look = np.arange(-5, 3.4, 0.021)
        psi_look = -(10**log_h_look).reshape(400,1)
        theta_look, K_look = model.WRC_HCF(psi_look)
        lookup = pd.DataFrame({'theta': theta_look.flatten(), 'psi': psi_look.flatten(), 'K': K_look.flatten()})
        lookup.to_csv(f"{directory}lookup.csv", index = False)

        # 保存 Alfa Lookup Table (严格遍历逻辑)
        psi_look1 = np.arange(1, 15000.01, 0.5)
        psi_look2 = psi_look1.reshape(-1, 1) 
        alfa_look = model.get_alpha(psi_look2)
        lookup_alfa = pd.DataFrame({'psi': psi_look2.flatten(), 'alfa': alfa_look.flatten()})
        lookup_alfa.to_csv(f"{directory}lookup_alfa.csv", index = False)

        print(f"Stage [0.1, {end_t}] finished and saved.")

# for google Colab
# from google.colab import drive
# drive.mount("/content/drive")


hydrus = 'clay_loam'
noise = [0.001]
depth_increment = [1, 2, 3] # depths increment: 1 means every 2 cm, 2, means every 4 cm, 3 ,eams: 6cm, 4 means: 8 cm
num_layers_psi = [2]
num_neurons_psi = [40]
num_layers_theta = [1, 2, 3]
num_neurons_theta = [10, 20, 40]
num_layers_K = [1, 2, 3]
num_neurons_K = [10, 20, 40]
number_random = [111]

main_loop(hydrus, depth_increment[0], noise[0], num_layers_psi[0], num_neurons_psi[0], num_layers_theta[0], num_neurons_theta[1], num_layers_K[0], num_neurons_K[1], number_random[0])

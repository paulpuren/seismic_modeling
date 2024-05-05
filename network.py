import numpy as np
import time
import pygmsh
from pyDOE import lhs
import matplotlib
import platform
if platform.system()=='Linux':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
if platform.system()=='Windows':
    from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import pandas as pd
import shutil
import pickle
import math
import scipy.io

# Setup GPU for training (use tensorflow v1.9 for CuDNNLSTM)
import tensorflow as tf
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'  # CPU:-1; GPU0: 1; GPU1: 0;
np.random.seed(1111)
tf.set_random_seed(1111)

class DeepHPM:
    # Initialize the class
    def __init__(self, Collo, SRC, INTF, IC, LW, UP, RT, LF, disp_layers, vel_layers, sig_layers, lb, ub, dispDir=[], velDir=[], sigDir=[]):

        # Count for callback function
        self.count = 0

        # Bounds
        self.lb = lb
        self.ub = ub

        # Mat. properties
        # self.E = 2.5
        self.mu = 0.25
        self.rho = 0.002

        # P wave velocity: sqrt((lam+2nu)/rho)=1.732
        INTF1,  INTF2 = INTF
        LW1, LW2, LW3 = LW
        RT1, RT2, RT3 = RT
        LF1, LF2, LF3 = LF
        UP1, UP2      = UP
        SRC1, SRC2, SRC3 = SRC
        Collo1, Collo2, Collo3 = Collo

        # Collocation point
        self.x_c1 = Collo1[:, 0:1]
        self.y_c1 = Collo1[:, 1:2]
        self.t_c1 = Collo1[:, 2:3]

        self.x_c2 = Collo2[:, 0:1]
        self.y_c2 = Collo2[:, 1:2]
        self.t_c2 = Collo2[:, 2:3]

        self.x_c3 = Collo3[:, 0:1]
        self.y_c3 = Collo3[:, 1:2]
        self.t_c3 = Collo3[:, 2:3]

        # Source wave
        self.x_SRC1 = SRC1[:, 0:1]
        self.y_SRC1 = SRC1[:, 1:2]
        self.t_SRC1 = SRC1[:, 2:3]
        self.s22_SRC1 = SRC1[:, 3:4]

        self.x_SRC2 = SRC2[:, 0:1]
        self.y_SRC2 = SRC2[:, 1:2]
        self.t_SRC2 = SRC2[:, 2:3]

        self.x_SRC3 = SRC3[:, 0:1]
        self.y_SRC3 = SRC3[:, 1:2]
        self.t_SRC3 = SRC3[:, 2:3]

        self.x_INTF1 = INTF1[:, 0:1]
        self.y_INTF1 = INTF1[:, 1:2]
        self.t_INTF1 = INTF1[:, 2:3]

        self.x_INTF2 = INTF2[:, 0:1]
        self.y_INTF2 = INTF2[:, 1:2]
        self.t_INTF2 = INTF2[:, 2:3]

        # Initial condition point
        self.x_IC = IC[:, 0:1]
        self.y_IC = IC[:, 1:2]
        self.t_IC = IC[:, 2:3]
        # self.u0_IC = IC[:, 3:4]
        # self.u1_IC = IC[:, 4:5]
        # self.v0_IC = IC[:, 5:6]
        # self.v1_IC = IC[:, 6:7]
        # self.s11_IC = IC[:, 7:8]
        # self.s22_IC = IC[:, 8:9]
        # self.s12_IC = IC[:, 9:10]

        # Upper boundary condition point, free surface
        self.x_UP1 = UP1[:, 0:1]
        self.y_UP1 = UP1[:, 1:2]
        self.t_UP1 = UP1[:, 2:3]

        self.x_UP2 = UP2[:, 0:1]
        self.y_UP2 = UP2[:, 1:2]
        self.t_UP2 = UP2[:, 2:3]

        self.x_LW1 = LW1[:, 0:1]
        self.y_LW1 = LW1[:, 1:2]
        self.t_LW1 = LW1[:, 2:3]

        self.x_LW2 = LW2[:, 0:1]
        self.y_LW2 = LW2[:, 1:2]
        self.t_LW2 = LW2[:, 2:3]

        self.x_LW3 = LW3[:, 0:1]
        self.y_LW3 = LW3[:, 1:2]
        self.t_LW3 = LW3[:, 2:3]

        self.x_LF1 = LF1[:, 0:1]
        self.y_LF1 = LF1[:, 1:2]
        self.t_LF1 = LF1[:, 2:3]

        self.x_LF2 = LF2[:, 0:1]
        self.y_LF2 = LF2[:, 1:2]
        self.t_LF2 = LF2[:, 2:3]

        self.x_LF3 = LF3[:, 0:1]
        self.y_LF3 = LF3[:, 1:2]
        self.t_LF3 = LF3[:, 2:3]

        self.x_RT1 = RT1[:, 0:1]
        self.y_RT1 = RT1[:, 1:2]
        self.t_RT1 = RT1[:, 2:3]

        self.x_RT2 = RT2[:, 0:1]
        self.y_RT2 = RT2[:, 1:2]
        self.t_RT2 = RT2[:, 2:3]

        self.x_RT3 = RT3[:, 0:1]
        self.y_RT3 = RT3[:, 1:2]
        self.t_RT3 = RT3[:, 2:3]

        # Define layers
        disp_layers1, disp_layers2, disp_layers3 = disp_layers
        vel_layers1, vel_layers2, vel_layers3 = vel_layers
        sig_layers1, sig_layers2, sig_layers3 = sig_layers

        # Initialize NNs
        if not dispDir:
            self.disp_weights1, self.disp_biases1 = self.initialize_NN(disp_layers1)
            self.disp_weights2, self.disp_biases2 = self.initialize_NN(disp_layers2)
            # self.disp_weights3, self.disp_biases3 = self.initialize_NN(disp_layers3)
        else:
            dispDir1, dispDir2, dispDir3 = dispDir
            self.disp_weights1, self.disp_biases1 = self.load_NN(dispDir1, disp_layers1)
            self.disp_weights2, self.disp_biases2 = self.load_NN(dispDir2, disp_layers2)
            # self.disp_weights3, self.disp_biases3 = self.load_NN(dispDir3, disp_layers3)


        if not velDir:
            self.vel_weights1, self.vel_biases1 = self.initialize_NN(vel_layers1)
            self.vel_weights2, self.vel_biases2 = self.initialize_NN(vel_layers2)
            # self.vel_weights3, self.vel_biases3 = self.initialize_NN(vel_layers3)
        else:
            velDir1, velDir2, velDir3 = velDir
            self.vel_weights1, self.vel_biases1 = self.load_NN(velDir1, vel_layers1)
            self.vel_weights2, self.vel_biases2 = self.load_NN(velDir2, vel_layers2)
            # self.vel_weights3, self.vel_biases3 = self.load_NN(velDir3, vel_layers3)


        if not sigDir:
            self.sig_weights1, self.sig_biases1 = self.initialize_NN(sig_layers1)
            self.sig_weights2, self.sig_biases2 = self.initialize_NN(sig_layers2)
            # self.sig_weights3, self.sig_biases3 = self.initialize_NN(sig_layers3)
        else:
            sigDir1, sigDir2, sigDir3 = sigDir
            self.sig_weights1, self.sig_biases1 = self.load_NN(sigDir1, sig_layers1)
            self.sig_weights2, self.sig_biases2 = self.load_NN(sigDir2, sig_layers2)
            # self.sig_weights3, self.sig_biases3 = self.load_NN(sigDir3, sig_layers3)

        self.var_list = self.disp_weights1 + self.disp_biases1 + self.disp_weights2 + self.disp_biases2\
                        + self.vel_weights1 + self.vel_biases1 + self.vel_weights2 + self.vel_biases2\
                        + self.sig_weights1 + self.sig_biases1 + self.sig_weights2 + self.sig_biases2

        self.part1_var_list = self.disp_weights1 + self.disp_biases1\
                             + self.vel_weights1 + self.vel_biases1\
                             + self.sig_weights1 + self.sig_biases1

        self.part2_var_list = self.disp_weights2 + self.disp_biases2\
                             + self.vel_weights2 + self.vel_biases2\
                             + self.sig_weights2 + self.sig_biases2

        # tf placeholders
        self.learning_rate = tf.placeholder(tf.float64, shape=[])
        self.x_tf = tf.placeholder(tf.float64, shape=[None, self.x_c1.shape[1]])    # Point for postprocessing
        self.y_tf = tf.placeholder(tf.float64, shape=[None, self.y_c1.shape[1]])
        self.t_tf = tf.placeholder(tf.float64, shape=[None, self.t_c1.shape[1]])

        self.x_c1_tf = tf.placeholder(tf.float64, shape=[None, self.x_c1.shape[1]])
        self.y_c1_tf = tf.placeholder(tf.float64, shape=[None, self.y_c1.shape[1]])
        self.t_c1_tf = tf.placeholder(tf.float64, shape=[None, self.t_c1.shape[1]])

        self.x_c2_tf = tf.placeholder(tf.float64, shape=[None, self.x_c2.shape[1]])
        self.y_c2_tf = tf.placeholder(tf.float64, shape=[None, self.y_c2.shape[1]])
        self.t_c2_tf = tf.placeholder(tf.float64, shape=[None, self.t_c2.shape[1]])

        self.x_c3_tf = tf.placeholder(tf.float64, shape=[None, self.x_c3.shape[1]])
        self.y_c3_tf = tf.placeholder(tf.float64, shape=[None, self.y_c3.shape[1]])
        self.t_c3_tf = tf.placeholder(tf.float64, shape=[None, self.t_c3.shape[1]])

        self.x_SRC1_tf = tf.placeholder(tf.float64, shape=[None, self.x_SRC1.shape[1]])
        self.y_SRC1_tf = tf.placeholder(tf.float64, shape=[None, self.y_SRC1.shape[1]])
        self.t_SRC1_tf = tf.placeholder(tf.float64, shape=[None, self.t_SRC1.shape[1]])
        self.s22_SRC1_tf = tf.placeholder(tf.float64, shape=[None, self.s22_SRC1.shape[1]])

        self.x_SRC2_tf = tf.placeholder(tf.float64, shape=[None, self.x_SRC2.shape[1]])
        self.y_SRC2_tf = tf.placeholder(tf.float64, shape=[None, self.y_SRC2.shape[1]])
        self.t_SRC2_tf = tf.placeholder(tf.float64, shape=[None, self.t_SRC2.shape[1]])

        self.x_SRC3_tf = tf.placeholder(tf.float64, shape=[None, self.x_SRC3.shape[1]])
        self.y_SRC3_tf = tf.placeholder(tf.float64, shape=[None, self.y_SRC3.shape[1]])
        self.t_SRC3_tf = tf.placeholder(tf.float64, shape=[None, self.t_SRC3.shape[1]])

        self.x_IC_tf = tf.placeholder(tf.float64, shape=[None, self.x_IC.shape[1]])
        self.y_IC_tf = tf.placeholder(tf.float64, shape=[None, self.y_IC.shape[1]])
        self.t_IC_tf = tf.placeholder(tf.float64, shape=[None, self.t_IC.shape[1]])
        # self.u0_IC_tf = tf.placeholder(tf.float64, shape=[None, self.u0_IC.shape[1]])
        # self.u1_IC_tf = tf.placeholder(tf.float64, shape=[None, self.u1_IC.shape[1]])
        # self.v0_IC_tf = tf.placeholder(tf.float64, shape=[None, self.v0_IC.shape[1]])
        # self.v1_IC_tf = tf.placeholder(tf.float64, shape=[None, self.v1_IC.shape[1]])
        # self.s11_IC_tf = tf.placeholder(tf.float64, shape=[None, self.s11_IC.shape[1]])
        # self.s22_IC_tf = tf.placeholder(tf.float64, shape=[None, self.s22_IC.shape[1]])
        # self.s12_IC_tf = tf.placeholder(tf.float64, shape=[None, self.s12_IC.shape[1]])

        self.x_UP1_tf = tf.placeholder(tf.float64, shape=[None, self.x_UP1.shape[1]])
        self.y_UP1_tf = tf.placeholder(tf.float64, shape=[None, self.y_UP1.shape[1]])
        self.t_UP1_tf = tf.placeholder(tf.float64, shape=[None, self.t_UP1.shape[1]])

        self.x_UP2_tf = tf.placeholder(tf.float64, shape=[None, self.x_UP2.shape[1]])
        self.y_UP2_tf = tf.placeholder(tf.float64, shape=[None, self.y_UP2.shape[1]])
        self.t_UP2_tf = tf.placeholder(tf.float64, shape=[None, self.t_UP2.shape[1]])

        self.x_LW1_tf = tf.placeholder(tf.float64, shape=[None, self.x_LW1.shape[1]])
        self.y_LW1_tf = tf.placeholder(tf.float64, shape=[None, self.y_LW1.shape[1]])
        self.t_LW1_tf = tf.placeholder(tf.float64, shape=[None, self.t_LW1.shape[1]])

        self.x_LW2_tf = tf.placeholder(tf.float64, shape=[None, self.x_LW2.shape[1]])
        self.y_LW2_tf = tf.placeholder(tf.float64, shape=[None, self.y_LW2.shape[1]])
        self.t_LW2_tf = tf.placeholder(tf.float64, shape=[None, self.t_LW2.shape[1]])

        self.x_LW3_tf = tf.placeholder(tf.float64, shape=[None, self.x_LW3.shape[1]])
        self.y_LW3_tf = tf.placeholder(tf.float64, shape=[None, self.y_LW3.shape[1]])
        self.t_LW3_tf = tf.placeholder(tf.float64, shape=[None, self.t_LW3.shape[1]])

        self.x_LF1_tf = tf.placeholder(tf.float64, shape=[None, self.x_LF1.shape[1]])
        self.y_LF1_tf = tf.placeholder(tf.float64, shape=[None, self.y_LF1.shape[1]])
        self.t_LF1_tf = tf.placeholder(tf.float64, shape=[None, self.t_LF1.shape[1]])

        self.x_LF2_tf = tf.placeholder(tf.float64, shape=[None, self.x_LF2.shape[1]])
        self.y_LF2_tf = tf.placeholder(tf.float64, shape=[None, self.y_LF2.shape[1]])
        self.t_LF2_tf = tf.placeholder(tf.float64, shape=[None, self.t_LF2.shape[1]])

        self.x_LF3_tf = tf.placeholder(tf.float64, shape=[None, self.x_LF3.shape[1]])
        self.y_LF3_tf = tf.placeholder(tf.float64, shape=[None, self.y_LF3.shape[1]])
        self.t_LF3_tf = tf.placeholder(tf.float64, shape=[None, self.t_LF3.shape[1]])

        self.x_RT1_tf = tf.placeholder(tf.float64, shape=[None, self.x_RT1.shape[1]])
        self.y_RT1_tf = tf.placeholder(tf.float64, shape=[None, self.y_RT1.shape[1]])
        self.t_RT1_tf = tf.placeholder(tf.float64, shape=[None, self.t_RT1.shape[1]])

        self.x_RT2_tf = tf.placeholder(tf.float64, shape=[None, self.x_RT2.shape[1]])
        self.y_RT2_tf = tf.placeholder(tf.float64, shape=[None, self.y_RT2.shape[1]])
        self.t_RT2_tf = tf.placeholder(tf.float64, shape=[None, self.t_RT2.shape[1]])

        self.x_RT3_tf = tf.placeholder(tf.float64, shape=[None, self.x_RT3.shape[1]])
        self.y_RT3_tf = tf.placeholder(tf.float64, shape=[None, self.y_RT3.shape[1]])
        self.t_RT3_tf = tf.placeholder(tf.float64, shape=[None, self.t_RT3.shape[1]])

        self.x_INTF1_tf = tf.placeholder(tf.float64, shape=[None, self.x_INTF1.shape[1]])
        self.y_INTF1_tf = tf.placeholder(tf.float64, shape=[None, self.y_INTF1.shape[1]])
        self.t_INTF1_tf = tf.placeholder(tf.float64, shape=[None, self.t_INTF1.shape[1]])

        self.x_INTF2_tf = tf.placeholder(tf.float64, shape=[None, self.x_INTF2.shape[1]])
        self.y_INTF2_tf = tf.placeholder(tf.float64, shape=[None, self.y_INTF2.shape[1]])
        self.t_INTF2_tf = tf.placeholder(tf.float64, shape=[None, self.t_INTF2.shape[1]])

        # tf graphs
        self.u0_pred1, self.u1_pred1, self.v0_pred1, self.v1_pred1, self.s11_pred1, self.s22_pred1, self.s12_pred1 = self.net_uv1(self.x_tf, self.y_tf, self.t_tf)
        self.u0_pred2, self.u1_pred2, self.v0_pred2, self.v1_pred2, self.s11_pred2, self.s22_pred2, self.s12_pred2 = self.net_uv2(self.x_tf, self.y_tf, self.t_tf)
        # self.u0_pred3, self.u1_pred3, self.v0_pred3, self.v1_pred3, self.s11_pred3, self.s22_pred3, self.s12_pred3 = self.net_uv3(self.x_tf, self.y_tf, self.t_tf)

        _, _, _, _, _, self.s22_UP1_pred, self.s12_UP1_pred = self.net_uv1(self.x_UP1_tf, self.y_UP1_tf, self.t_UP1_tf)
        _, _, _, _, _, self.s22_UP2_pred, self.s12_UP2_pred = self.net_uv2(self.x_UP2_tf, self.y_UP2_tf, self.t_UP2_tf)

        self.u0_INTF1_pred1, self.u1_INTF1_pred1, self.v0_INTF1_pred1, self.v1_INTF1_pred1, self.s11_INTF1_pred1, self.s22_INTF1_pred1, self.s12_INTF1_pred1 = self.net_uv1(self.x_INTF1_tf, self.y_INTF1_tf, self.t_INTF1_tf)
        self.u0_INTF1_pred2, self.u1_INTF1_pred2, self.v0_INTF1_pred2, self.v1_INTF1_pred2, self.s11_INTF1_pred2, self.s22_INTF1_pred2, self.s12_INTF1_pred2 = self.net_uv2(self.x_INTF1_tf, self.y_INTF1_tf, self.t_INTF1_tf)

        # self.u0_INTF2_pred2, self.u1_INTF2_pred2, self.v0_INTF2_pred2, self.v1_INTF2_pred2, self.s11_INTF2_pred2, self.s22_INTF2_pred2, self.s12_INTF2_pred2 = self.net_uv2(self.x_INTF2_tf, self.y_INTF2_tf, self.t_INTF2_tf)
        # self.u0_INTF2_pred3, self.u1_INTF2_pred3, self.v0_INTF2_pred3, self.v1_INTF2_pred3, self.s11_INTF2_pred3, self.s22_INTF2_pred3, self.s12_INTF2_pred3 = self.net_uv3(self.x_INTF2_tf, self.y_INTF2_tf, self.t_INTF2_tf)

        self.u0_IC_pred, self.u1_IC_pred, self.v0_IC_pred, self.v1_IC_pred, self.s11_IC_pred, self.s22_IC_pred, self.s12_IC_pred = self.net_uv1(self.x_IC_tf, self.y_IC_tf, self.t_IC_tf)
        _, _, _, _, _, self.s22_SRC1_pred, self.s12_SRC1_pred = self.net_uv1(self.x_SRC1_tf, self.y_SRC1_tf, self.t_SRC1_tf)
        _, _, _, _, _, self.s22_SRC2_pred, self.s12_SRC2_pred = self.net_uv2(self.x_SRC2_tf, self.y_SRC2_tf, self.t_SRC2_tf)
        # _, _, _, _, _, self.s22_SRC3_pred, self.s12_SRC3_pred = self.net_uv3(self.x_SRC3_tf, self.y_SRC3_tf, self.t_SRC3_tf)

        _, self.uyy_LF1_pred, _, self.vyy_LF1_pred, self.uxt_LF1_pred, self.uyt_LF1_pred, self.vxt_LF1_pred, self.vyt_LF1_pred, self.utt_LF1_pred, self.vtt_LF1_pred, \
            self.CL_LF1, self.CT_LF1 = self.net_2nd_grad1(self.x_LF1_tf, self.y_LF1_tf, self.t_LF1_tf)
        _, self.uyy_RT1_pred, _, self.vyy_RT1_pred, self.uxt_RT1_pred, self.uyt_RT1_pred, self.vxt_RT1_pred, self.vyt_RT1_pred, self.utt_RT1_pred, self.vtt_RT1_pred, \
                self.CL_RT1, self.CT_RT1 = self.net_2nd_grad1(self.x_RT1_tf, self.y_RT1_tf, self.t_RT1_tf)
        self.uxx_LW1_pred, _, self.vxx_LW1_pred, _, self.uxt_LW1_pred, self.uyt_LW1_pred, self.vxt_LW1_pred, self.vyt_LW1_pred, self.utt_LW1_pred, self.vtt_LW1_pred, \
                self.CL_LW1, self.CT_LW1 = self.net_2nd_grad1(self.x_LW1_tf, self.y_LW1_tf, self.t_LW1_tf)

        _, self.uyy_LF2_pred, _, self.vyy_LF2_pred, self.uxt_LF2_pred, self.uyt_LF2_pred, self.vxt_LF2_pred, self.vyt_LF2_pred, self.utt_LF2_pred, self.vtt_LF2_pred, \
            self.CL_LF2, self.CT_LF2 = self.net_2nd_grad2(self.x_LF2_tf, self.y_LF2_tf, self.t_LF2_tf)
        _, self.uyy_RT2_pred, _, self.vyy_RT2_pred, self.uxt_RT2_pred, self.uyt_RT2_pred, self.vxt_RT2_pred, self.vyt_RT2_pred, self.utt_RT2_pred, self.vtt_RT2_pred, \
                self.CL_RT2, self.CT_RT2 = self.net_2nd_grad2(self.x_RT2_tf, self.y_RT2_tf, self.t_RT2_tf)
        self.uxx_LW2_pred, _, self.vxx_LW2_pred, _, self.uxt_LW2_pred, self.uyt_LW2_pred, self.vxt_LW2_pred, self.vyt_LW2_pred, self.utt_LW2_pred, self.vtt_LW2_pred, \
                self.CL_LW2, self.CT_LW2 = self.net_2nd_grad2(self.x_LW2_tf, self.y_LW2_tf, self.t_LW2_tf)

        # _, self.uyy_LF3_pred, _, self.vyy_LF3_pred, self.uxt_LF3_pred, self.uyt_LF3_pred, self.vxt_LF3_pred, self.vyt_LF3_pred, self.utt_LF3_pred, self.vtt_LF3_pred, \
        #     self.CL_LF3, self.CT_LF3 = self.net_2nd_grad3(self.x_LF3_tf, self.y_LF3_tf, self.t_LF3_tf)
        # _, self.uyy_RT3_pred, _, self.vyy_RT3_pred, self.uxt_RT3_pred, self.uyt_RT3_pred, self.vxt_RT3_pred, self.vyt_RT3_pred, self.utt_RT3_pred, self.vtt_RT3_pred, \
        #         self.CL_RT3, self.CT_RT3 = self.net_2nd_grad3(self.x_RT3_tf, self.y_RT3_tf, self.t_RT3_tf)
        # self.uxx_LW3_pred, _, self.vxx_LW3_pred, _, self.uxt_LW3_pred, self.uyt_LW3_pred, self.vxt_LW3_pred, self.vyt_LW3_pred, self.utt_LW3_pred, self.vtt_LW3_pred, \
        #         self.CL_LW3, self.CT_LW3 = self.net_2nd_grad3(self.x_LW3_tf, self.y_LW3_tf, self.t_LW3_tf)

        self.f_x_pred1, self.f_y_pred1, self.f_v0_pred1, self.f_v1_pred1, self.f_s11_pred1, self.f_s22_pred1, self.f_s12_pred1 = self.net_f_sig1(self.x_c1_tf, self.y_c1_tf, self.t_c1_tf)
        self.f_x_pred2, self.f_y_pred2, self.f_v0_pred2, self.f_v1_pred2, self.f_s11_pred2, self.f_s22_pred2, self.f_s12_pred2 = self.net_f_sig2(self.x_c2_tf, self.y_c2_tf, self.t_c2_tf)
        # self.f_x_pred3, self.f_y_pred3, self.f_v0_pred3, self.f_v1_pred3, self.f_s11_pred3, self.f_s22_pred3, self.f_s12_pred3 = self.net_f_sig3(self.x_c3_tf, self.y_c3_tf, self.t_c3_tf)

        # self.loss_IC = 5*tf.reduce_mean(tf.square(self.v0_IC_pred - self.v0_IC_tf)) \
        #                + 5*tf.reduce_mean(tf.square(self.v1_IC_pred - self.v1_IC_tf))\
        #                + 5*tf.reduce_mean(tf.square(self.u0_IC_pred - self.u0_IC_tf)) \
        #                + 5*tf.reduce_mean(tf.square(self.u1_IC_pred - self.u1_IC_tf)) \
        #                + tf.reduce_mean(tf.square(self.s11_IC_pred - self.s11_IC_tf))\
        #                + tf.reduce_mean(tf.square(self.s22_IC_pred - self.s22_IC_tf))\
        #                + tf.reduce_mean(tf.square(self.s12_IC_pred - self.s12_IC_tf))
        self.loss_IC = 5*tf.reduce_mean(tf.square(self.v0_IC_pred)) \
                       + 5*tf.reduce_mean(tf.square(self.v1_IC_pred))\
                       + 5*tf.reduce_mean(tf.square(self.u0_IC_pred)) \
                       + 5*tf.reduce_mean(tf.square(self.u1_IC_pred)) \
                       + tf.reduce_mean(tf.square(self.s11_IC_pred))\
                       + tf.reduce_mean(tf.square(self.s22_IC_pred))\
                       + tf.reduce_mean(tf.square(self.s12_IC_pred))
        self.loss_INTF1 = 5*tf.reduce_mean(tf.square(self.u0_INTF1_pred1 - self.u0_INTF1_pred2)) \
                       + 5*tf.reduce_mean(tf.square(self.u1_INTF1_pred1 - self.u1_INTF1_pred2)) \
                       + 5*tf.reduce_mean(tf.square(self.v0_INTF1_pred1 - self.v0_INTF1_pred2)) \
                       + 5*tf.reduce_mean(tf.square(self.v1_INTF1_pred1 - self.v1_INTF1_pred2)) \
                       + tf.reduce_mean(tf.square(self.s11_INTF1_pred1 - self.s11_INTF1_pred2))\
                       + tf.reduce_mean(tf.square(self.s22_INTF1_pred1 - self.s22_INTF1_pred2))\
                       + tf.reduce_mean(tf.square(self.s12_INTF1_pred1 - self.s12_INTF1_pred2))
        # self.loss_INTF2 = 5*tf.reduce_mean(tf.square(self.u0_INTF2_pred2 - self.u0_INTF2_pred3)) \
        #                + 5*tf.reduce_mean(tf.square(self.u1_INTF2_pred2 - self.u1_INTF2_pred3)) \
        #                + 5*tf.reduce_mean(tf.square(self.v0_INTF2_pred2 - self.v0_INTF2_pred3)) \
        #                + 5*tf.reduce_mean(tf.square(self.v1_INTF2_pred2 - self.v1_INTF2_pred3)) \
        #                + tf.reduce_mean(tf.square(self.s11_INTF2_pred2 - self.s11_INTF2_pred3))\
        #                + tf.reduce_mean(tf.square(self.s22_INTF2_pred2 - self.s22_INTF2_pred3))\
        #                + tf.reduce_mean(tf.square(self.s12_INTF2_pred2 - self.s12_INTF2_pred3))
        self.loss_uv_f1 = tf.reduce_mean(tf.square(self.f_x_pred1)) \
                         + tf.reduce_mean(tf.square(self.f_y_pred1))
        self.loss_uv_f2 = tf.reduce_mean(tf.square(self.f_x_pred2)) \
                         + tf.reduce_mean(tf.square(self.f_y_pred2))
        # self.loss_uv_f3 = tf.reduce_mean(tf.square(self.f_x_pred3)) \
        #                  + tf.reduce_mean(tf.square(self.f_y_pred3))
        self.loss_vel_f1 = tf.reduce_mean(tf.square(self.f_v0_pred1)) \
                         + tf.reduce_mean(tf.square(self.f_v1_pred1))
        self.loss_vel_f2 = tf.reduce_mean(tf.square(self.f_v0_pred2)) \
                         + tf.reduce_mean(tf.square(self.f_v1_pred2))
        # self.loss_vel_f3 = tf.reduce_mean(tf.square(self.f_v0_pred3)) \
        #                  + tf.reduce_mean(tf.square(self.f_v1_pred3))
        self.loss_s_f1 = tf.reduce_mean(tf.square(self.f_s11_pred1)) \
                        + tf.reduce_mean(tf.square(self.f_s22_pred1)) \
                        + tf.reduce_mean(tf.square(self.f_s12_pred1))
        self.loss_s_f2 = tf.reduce_mean(tf.square(self.f_s11_pred2)) \
                        + tf.reduce_mean(tf.square(self.f_s22_pred2)) \
                        + tf.reduce_mean(tf.square(self.f_s12_pred2))
        # self.loss_s_f3 = tf.reduce_mean(tf.square(self.f_s11_pred3)) \
        #                 + tf.reduce_mean(tf.square(self.f_s22_pred3)) \
        #                 + tf.reduce_mean(tf.square(self.f_s12_pred3))
        self.loss_SRC1 = tf.reduce_mean(tf.square(self.s22_SRC1_pred - self.s22_SRC1_tf)) \
                         + tf.reduce_mean(tf.square(self.s12_SRC1_pred))
        self.loss_SRC2 = tf.reduce_mean(tf.square(self.s22_SRC2_pred)) \
                         + tf.reduce_mean(tf.square(self.s12_SRC2_pred))
        # self.loss_SRC3 = tf.reduce_mean(tf.square(self.s22_SRC3_pred)) \
        #                  + tf.reduce_mean(tf.square(self.s12_SRC3_pred))
        self.loss_NB1 = tf.reduce_mean(tf.square(self.s22_UP1_pred)) \
                       + tf.reduce_mean(tf.square(self.s12_UP1_pred))
        self.loss_NB2 = tf.reduce_mean(tf.square(self.s22_UP2_pred)) \
                       + tf.reduce_mean(tf.square(self.s12_UP2_pred))
        self.loss_NBC_LF_2nd1 = tf.reduce_mean(tf.square(-self.uxt_LF1_pred + self.utt_LF1_pred/self.CL_LF1 + (self.CT_LF1/self.CL_LF1-1)*self.vyt_LF1_pred + (self.CL_LF1/2-self.CT_LF1) * self.uyy_LF1_pred)) \
                            + tf.reduce_mean(tf.square(-self.vxt_LF1_pred + self.vtt_LF1_pred/self.CT_LF1 + (1-self.CL_LF1/self.CT_LF1)*self.uyt_LF1_pred + (self.CT_LF1/2-self.CL_LF1) * self.vyy_LF1_pred))
        self.loss_NBC_RT_2nd1 = tf.reduce_mean(tf.square(self.uxt_RT1_pred + self.utt_RT1_pred/self.CL_RT1 - (self.CT_RT1/self.CL_RT1-1)*self.vyt_RT1_pred + (self.CL_RT1/2-self.CT_RT1) * self.uyy_RT1_pred)) \
                            + tf.reduce_mean(tf.square(self.vxt_RT1_pred + self.vtt_RT1_pred/self.CT_RT1 - (1-self.CL_RT1/self.CT_RT1)*self.uyt_RT1_pred + (self.CT_RT1/2-self.CL_RT1) * self.vyy_RT1_pred))
        self.loss_NBC_LW_2nd1 = tf.reduce_mean(tf.square(-self.vyt_LW1_pred + self.vtt_LW1_pred/self.CL_LW1 + (self.CT_LW1/self.CL_LW1-1)*self.uxt_LW1_pred + (self.CL_LW1/2-self.CT_LW1) * self.vxx_LW1_pred)) \
                            + tf.reduce_mean(tf.square(-self.uyt_LW1_pred + self.utt_LW1_pred/self.CT_LW1 + (1-self.CL_LW1/self.CT_LW1)*self.vxt_LW1_pred + (self.CT_LW1/2-self.CL_LW1) * self.uxx_LW1_pred))

        self.loss_NBC_LF_2nd2 = tf.reduce_mean(tf.square(-self.uxt_LF2_pred + self.utt_LF2_pred/self.CL_LF2 + (self.CT_LF2/self.CL_LF2-1)*self.vyt_LF2_pred + (self.CL_LF2/2-self.CT_LF2) * self.uyy_LF2_pred)) \
                            + tf.reduce_mean(tf.square(-self.vxt_LF2_pred + self.vtt_LF2_pred/self.CT_LF2 + (1-self.CL_LF2/self.CT_LF2)*self.uyt_LF2_pred + (self.CT_LF2/2-self.CL_LF2) * self.vyy_LF2_pred))
        self.loss_NBC_RT_2nd2 = tf.reduce_mean(tf.square(self.uxt_RT2_pred + self.utt_RT2_pred/self.CL_RT2 - (self.CT_RT2/self.CL_RT2-1)*self.vyt_RT2_pred + (self.CL_RT2/2-self.CT_RT2) * self.uyy_RT2_pred)) \
                            + tf.reduce_mean(tf.square(self.vxt_RT2_pred + self.vtt_RT2_pred/self.CT_RT2 - (1-self.CL_RT2/self.CT_RT2)*self.uyt_RT2_pred + (self.CT_RT2/2-self.CL_RT2) * self.vyy_RT2_pred))
        self.loss_NBC_LW_2nd2 = tf.reduce_mean(tf.square(-self.vyt_LW2_pred + self.vtt_LW2_pred/self.CL_LW2 + (self.CT_LW2/self.CL_LW2-1)*self.uxt_LW2_pred + (self.CL_LW2/2-self.CT_LW2) * self.vxx_LW2_pred)) \
                            + tf.reduce_mean(tf.square(-self.uyt_LW2_pred + self.utt_LW2_pred/self.CT_LW2 + (1-self.CL_LW2/self.CT_LW2)*self.vxt_LW2_pred + (self.CT_LW2/2-self.CL_LW2) * self.uxx_LW2_pred))

        # self.loss_NBC_LF_2nd3 = tf.reduce_mean(tf.square(-self.uxt_LF3_pred + self.utt_LF3_pred/self.CL_LF3 + (self.CT_LF3/self.CL_LF3-1)*self.vyt_LF3_pred + (self.CL_LF3/2-self.CT_LF3) * self.uyy_LF3_pred)) \
        #                     + tf.reduce_mean(tf.square(-self.vxt_LF3_pred + self.vtt_LF3_pred/self.CT_LF3 + (1-self.CL_LF3/self.CT_LF3)*self.uyt_LF3_pred + (self.CT_LF3/2-self.CL_LF3) * self.vyy_LF3_pred))
        # self.loss_NBC_RT_2nd3 = tf.reduce_mean(tf.square(self.uxt_RT3_pred + self.utt_RT3_pred/self.CL_RT3 - (self.CT_RT3/self.CL_RT3-1)*self.vyt_RT3_pred + (self.CL_RT3/2-self.CT_RT3) * self.uyy_RT3_pred)) \
        #                     + tf.reduce_mean(tf.square(self.vxt_RT3_pred + self.vtt_RT3_pred/self.CT_RT3 - (1-self.CL_RT3/self.CT_RT3)*self.uyt_RT3_pred + (self.CT_RT3/2-self.CL_RT3) * self.vyy_RT3_pred))
        # self.loss_NBC_LW_2nd3 = tf.reduce_mean(tf.square(-self.vyt_LW3_pred + self.vtt_LW3_pred/self.CL_LW3 + (self.CT_LW3/self.CL_LW3-1)*self.uxt_LW3_pred + (self.CL_LW3/2-self.CT_LW3) * self.vxx_LW3_pred)) \
        #                     + tf.reduce_mean(tf.square(-self.uyt_LW3_pred + self.utt_LW3_pred/self.CT_LW3 + (1-self.CL_LW3/self.CT_LW3)*self.vxt_LW3_pred + (self.CT_LW3/2-self.CL_LW3) * self.uxx_LW3_pred))


        self.loss1 = 80000*self.loss_uv_f1 + 10000*self.loss_s_f1 + 10*self.loss_SRC1 + 10*self.loss_NB1 + 5.0*self.loss_vel_f1 \
                     + 40000000.0*(self.loss_NBC_LF_2nd1 + self.loss_NBC_RT_2nd1 + self.loss_NBC_LW_2nd1) + 1 * self.loss_IC
        self.loss2 = 80000*self.loss_uv_f2 + 10000*self.loss_s_f2 + 10*self.loss_SRC2 + 10*self.loss_NB2 + 5.0*self.loss_vel_f2 \
                     + 40000000.0*(self.loss_NBC_LF_2nd2 + self.loss_NBC_RT_2nd2 + self.loss_NBC_LW_2nd2) + 5 * self.loss_INTF1
        # self.loss3 = 1000*self.loss_uv_f3 + 2*self.loss_s_f3 + 10*self.loss_SRC3 + 50.0*self.loss_vel_f3 \
        #              + 5000.0*(self.loss_NBC_LF_2nd3 + self.loss_NBC_RT_2nd3 + self.loss_NBC_LW_2nd3)
        # self.loss = self.loss1 + self.loss2 + self.loss3 + 50*self.loss_INTF1 + 50*self.loss_INTF2 + 50*self.loss_IC
        self.loss = self.loss1 + self.loss2

        # Optimizer for solution
        self.optimizer = tf.contrib.opt.ScipyOptimizerInterface(self.loss,
                                                                var_list=self.var_list,
                                                                method='L-BFGS-B',
                                                                options={'maxiter': 10000,
                                                                         'maxfun': 10000,
                                                                         'maxcor': 50,
                                                                         'maxls': 50,
                                                                         'ftol': 1 * np.finfo(float).eps})

        # Optimizer for solution
        self.optimizer_part1 = tf.contrib.opt.ScipyOptimizerInterface(self.loss1,
                                                                    var_list=self.part1_var_list,
                                                                    method='L-BFGS-B',
                                                                    options={'maxiter': 60000,
                                                                             'maxfun': 60000,
                                                                             'maxcor': 50,
                                                                             'maxls': 50,
                                                                             'ftol': 1 * np.finfo(float).eps})

        # Optimizer for solution
        self.optimizer_part2 = tf.contrib.opt.ScipyOptimizerInterface(self.loss2,
                                                                    var_list=self.part2_var_list,
                                                                    method='L-BFGS-B',
                                                                    options={'maxiter': 60000,
                                                                             'maxfun': 60000,
                                                                             'maxcor': 50,
                                                                             'maxls': 50,
                                                                             'ftol': 1 * np.finfo(float).eps})

        # self.optimizer_E = tf.contrib.opt.ScipyOptimizerInterface(self.loss_E,
        #                                                         var_list=self.E_weights + self.E_biases,
        #                                                         method='L-BFGS-B',
        #                                                         options={'maxiter': 10000,
        #                                                                  'maxfun': 10000,
        #                                                                  'maxcor': 50,
        #                                                                  'maxls': 50,
        #                                                                  'ftol': 1 * np.finfo(float).eps})

        self.optimizer_Adam = tf.train.AdamOptimizer(learning_rate=self.learning_rate)
        self.train_op_Adam = self.optimizer_Adam.minimize(self.loss,
                                                          var_list = self.var_list)

        # tf session
        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True,
                                                     log_device_placement=True))
        init = tf.global_variables_initializer()
        self.sess.run(init)

    def initialize_NN(self, layers):
        weights = []
        biases = []
        num_layers = len(layers)
        for l in range(0, num_layers - 1):
            W = self.sine_init(size=[layers[l], layers[l + 1]])
            b = tf.Variable(tf.zeros([1, layers[l + 1]], dtype=tf.float64), dtype=tf.float64)
            weights.append(W)
            biases.append(b)
        return weights, biases

    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
        return tf.Variable(tf.truncated_normal([in_dim, out_dim], stddev=xavier_stddev, dtype=tf.float64), dtype=tf.float64)

    def sine_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        w = tf.random_uniform([in_dim, out_dim], minval=-np.sqrt(6/in_dim)/1, maxval=np.sqrt(6/in_dim)/1, dtype=tf.float64)
        return tf.Variable(w, dtype=tf.float64)

    def save_NN_disp(self, fileDir, FLAG=1):
        if FLAG == 1:
            uv_weights = self.sess.run(self.disp_weights1)
            uv_biases = self.sess.run(self.disp_biases1)
        elif FLAG == 2:
            uv_weights = self.sess.run(self.disp_weights2)
            uv_biases = self.sess.run(self.disp_biases2)
        elif FLAG == 3:
            uv_weights = self.sess.run(self.disp_weights3)
            uv_biases = self.sess.run(self.disp_biases3)
        else:
            raise ValueError('Unrecognized FLAG: %s.'%str(FLAG))
        with open(fileDir, 'wb') as f:
            # pickle.dump([np.array(uv_weights), np.array(uv_biases)], f)
            pickle.dump([uv_weights, uv_biases], f)
            print("Save NN_disp parameters successfully...")

    def save_NN_vel(self, fileDir, FLAG=1):
        if FLAG == 1:
            uv_weights = self.sess.run(self.vel_weights1)
            uv_biases = self.sess.run(self.vel_biases1)
        elif FLAG == 2:
            uv_weights = self.sess.run(self.vel_weights2)
            uv_biases = self.sess.run(self.vel_biases2)
        elif FLAG == 3:
            uv_weights = self.sess.run(self.vel_weights3)
            uv_biases = self.sess.run(self.vel_biases3)
        else:
            raise ValueError('Unrecognized FLAG: %s.' % str(FLAG))
        with open(fileDir, 'wb') as f:
            # pickle.dump([np.array(uv_weights), np.array(uv_biases)], f)
            pickle.dump([uv_weights, uv_biases], f)
            print("Save NN_vel parameters successfully...")

    def save_NN_sig(self, fileDir, FLAG=1):
        if FLAG == 1:
            sig_weights = self.sess.run(self.sig_weights1)
            sig_biases = self.sess.run(self.sig_biases1)
        elif FLAG == 2:
            sig_weights = self.sess.run(self.sig_weights2)
            sig_biases = self.sess.run(self.sig_biases2)
        elif FLAG == 3:
            sig_weights = self.sess.run(self.sig_weights3)
            sig_biases = self.sess.run(self.sig_biases3)
        else:
            raise ValueError('Unrecognized FLAG: %s.' % str(FLAG))
        with open(fileDir, 'wb') as f:
            # pickle.dump([np.array(uv_weights), np.array(uv_biases)], f)
            pickle.dump([sig_weights, sig_biases], f)
            print("Save NN_sig parameters successfully...")

    # def save_NN_E(self, fileDir):
    #     E_weights = self.sess.run(self.E_weights)
    #     E_biases = self.sess.run(self.E_biases)
    #     with open(fileDir, 'wb') as f:
    #         # pickle.dump([np.array(uv_weights), np.array(uv_biases)], f)
    #         pickle.dump([E_weights, E_biases], f)
    #         print("Save NN_E parameters successfully...")

    def load_NN(self, fileDir, layers):
        weights = []
        biases = []
        num_layers = len(layers)
        with open(fileDir, 'rb') as f:
            uv_weights, uv_biases = pickle.load(f)
            # print(len(uv_weights))
            # print(np.shape(uv_weights))
            # print(num_layers)

            # Stored model must has the same # of layers
            assert num_layers == (len(uv_weights)+1)
            for num in range(0, num_layers - 1):
                W = tf.Variable(uv_weights[num], dtype=tf.float64)
                b = tf.Variable(uv_biases[num], dtype=tf.float64)
                weights.append(W)
                biases.append(b)
                print("Load NN parameters successfully...")
        return weights, biases

    def neural_net(self, X, weights, biases):
        num_layers = len(weights) + 1
        # H = X
        H = 2.0 * (X - self.lb) / (self.ub - self.lb) - 1.0
        for l in range(0, num_layers - 2):
            W = weights[l]
            b = biases[l]
            H = tf.sin(tf.add(tf.matmul(H, W), b))
        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y

    def net_uv1(self, x, y, t):
        # This NN return sigma_phi
        disp = self.neural_net(tf.concat([x, y, t], 1), self.disp_weights1, self.disp_biases1)
        vel = self.neural_net(tf.concat([x, y, t], 1), self.vel_weights1, self.vel_biases1)
        sig = self.neural_net(tf.concat([x, y, t], 1), self.sig_weights1, self.sig_biases1)
        u0 = disp[:, 0:1]
        u1 = disp[:, 1:2]
        v0 = vel[:, 0:1]
        v1 = vel[:, 1:2]
        s11 = sig[:, 0:1]
        s22 = sig[:, 1:2]
        s12 = sig[:, 2:3]
        return u0, u1, v0, v1, s11, s22, s12

    def net_uv2(self, x, y, t):
        # This NN return sigma_phi
        disp = self.neural_net(tf.concat([x, y, t], 1), self.disp_weights2, self.disp_biases2)
        vel = self.neural_net(tf.concat([x, y, t], 1), self.vel_weights2, self.vel_biases2)
        sig = self.neural_net(tf.concat([x, y, t], 1), self.sig_weights2, self.sig_biases2)
        u0 = disp[:, 0:1]
        u1 = disp[:, 1:2]
        v0 = vel[:, 0:1]
        v1 = vel[:, 1:2]
        s11 = sig[:, 0:1]
        s22 = sig[:, 1:2]
        s12 = sig[:, 2:3]
        return u0, u1, v0, v1, s11, s22, s12

    # def net_uv3(self, x, y, t):
    #     # This NN return sigma_phi
    #     disp = self.neural_net(tf.concat([x, y, t], 1), self.disp_weights3, self.disp_biases3)
    #     vel = self.neural_net(tf.concat([x, y, t], 1), self.vel_weights3, self.vel_biases3)
    #     sig = self.neural_net(tf.concat([x, y, t], 1), self.sig_weights3, self.sig_biases3)
    #     u0 = disp[:, 0:1]
    #     u1 = disp[:, 1:2]
    #     v0 = vel[:, 0:1]
    #     v1 = vel[:, 1:2]
    #     s11 = sig[:, 0:1]
    #     s22 = sig[:, 1:2]
    #     s12 = sig[:, 2:3]
    #     return u0, u1, v0, v1, s11, s22, s12

    def net_2nd_grad1(self, x, y, t):
        u, v, ut, vt, _, _, _ = self.net_uv1(x, y, t)
        y_map = y/1000
        E = 200 + 200 / (1.0 + tf.math.exp(-10.0 * (-y_map - 25)))
        lam = E * self.mu / (1 + self.mu) / (1 - 2 * self.mu)
        nu = E / 2 / (1 + self.mu)
        CL = ((lam + 2 * nu) / self.rho)**0.5
        CT = (nu / self.rho)**0.5

        ux = tf.gradients(u, x)[0]
        uxx = tf.gradients(ux, x)[0]
        vx = tf.gradients(v, x)[0]
        vxx = tf.gradients(vx, x)[0]
        uy = tf.gradients(u, y)[0]
        uyy = tf.gradients(uy, y)[0]
        vy = tf.gradients(v, y)[0]
        vyy = tf.gradients(vy, y)[0]

        uxt = tf.gradients(ut, x)[0]
        uyt = tf.gradients(ut, y)[0]
        vxt = tf.gradients(vt, x)[0]
        vyt = tf.gradients(vt, y)[0]
        # uxt = tf.gradients(ux, t)[0]
        # uyt = tf.gradients(uy, t)[0]
        # vxt = tf.gradients(vx, t)[0]
        # vyt = tf.gradients(vy, t)[0]
        utt = tf.gradients(ut, t)[0]
        vtt = tf.gradients(vt, t)[0]
        return uxx, uyy, vxx, vyy, uxt, uyt, vxt, vyt, utt, vtt, CL, CT

    def net_2nd_grad2(self, x, y, t):
        u, v, ut, vt, _, _, _ = self.net_uv2(x, y, t)
        y_map = y/1000
        E = 200 + 200 / (1.0 + tf.math.exp(-10.0 * (-y_map - 25)))
        lam = E * self.mu / (1 + self.mu) / (1 - 2 * self.mu)
        nu = E / 2 / (1 + self.mu)
        CL = ((lam + 2 * nu) / self.rho)**0.5
        CT = (nu / self.rho)**0.5

        ux = tf.gradients(u, x)[0]
        uxx = tf.gradients(ux, x)[0]
        vx = tf.gradients(v, x)[0]
        vxx = tf.gradients(vx, x)[0]
        uy = tf.gradients(u, y)[0]
        uyy = tf.gradients(uy, y)[0]
        vy = tf.gradients(v, y)[0]
        vyy = tf.gradients(vy, y)[0]

        uxt = tf.gradients(ut, x)[0]
        uyt = tf.gradients(ut, y)[0]
        vxt = tf.gradients(vt, x)[0]
        vyt = tf.gradients(vt, y)[0]
        # uxt = tf.gradients(ux, t)[0]
        # uyt = tf.gradients(uy, t)[0]
        # vxt = tf.gradients(vx, t)[0]
        # vyt = tf.gradients(vy, t)[0]
        utt = tf.gradients(ut, t)[0]
        vtt = tf.gradients(vt, t)[0]
        return uxx, uyy, vxx, vyy, uxt, uyt, vxt, vyt, utt, vtt, CL, CT

    # def net_2nd_grad3(self, x, y, t):
    #     u, v, ut, vt, _, _, _ = self.net_uv3(x, y, t)
    #     y_map = y/1000
    #     E = 4 * (50.0 - 0.20 * y_map + 24 * tf.math.exp(-(-y_map - 50) ** 2 / 1000))  # MPa
    #     lam = E * self.mu / (1 + self.mu) / (1 - 2 * self.mu)
    #     nu = E / 2 / (1 + self.mu)
    #     CL = ((lam + 2 * nu) / self.rho)**0.5
    #     CT = (nu / self.rho)**0.5
    #
    #     ux = tf.gradients(u, x)[0]
    #     uxx = tf.gradients(ux, x)[0]
    #     vx = tf.gradients(v, x)[0]
    #     vxx = tf.gradients(vx, x)[0]
    #     uy = tf.gradients(u, y)[0]
    #     uyy = tf.gradients(uy, y)[0]
    #     vy = tf.gradients(v, y)[0]
    #     vyy = tf.gradients(vy, y)[0]
    #
    #     uxt = tf.gradients(ut, x)[0]
    #     uyt = tf.gradients(ut, y)[0]
    #     vxt = tf.gradients(vt, x)[0]
    #     vyt = tf.gradients(vt, y)[0]
    #     # uxt = tf.gradients(ux, t)[0]
    #     # uyt = tf.gradients(uy, t)[0]
    #     # vxt = tf.gradients(vx, t)[0]
    #     # vyt = tf.gradients(vy, t)[0]
    #     utt = tf.gradients(ut, t)[0]
    #     vtt = tf.gradients(vt, t)[0]
    #     return uxx, uyy, vxx, vyy, uxt, uyt, vxt, vyt, utt, vtt, CL, CT

    def net_dot_e1(self, x, y, t):
        _, _, v0, v1, _, _, _ = self.net_uv1(x, y, t)
        # Strains rate
        dot_e11 = tf.gradients(v0, x)[0]
        dot_e22 = tf.gradients(v1, y)[0]
        dot_e12 = (tf.gradients(v0, y)[0] + tf.gradients(v1, x)[0])
        return dot_e11, dot_e22, dot_e12

    def net_dot_e2(self, x, y, t):
        _, _, v0, v1, _, _, _ = self.net_uv2(x, y, t)
        # Strains rate
        dot_e11 = tf.gradients(v0, x)[0]
        dot_e22 = tf.gradients(v1, y)[0]
        dot_e12 = (tf.gradients(v0, y)[0] + tf.gradients(v1, x)[0])
        return dot_e11, dot_e22, dot_e12

    # def net_dot_e3(self, x, y, t):
    #     _, _, v0, v1, _, _, _ = self.net_uv3(x, y, t)
    #     # Strains rate
    #     dot_e11 = tf.gradients(v0, x)[0]
    #     dot_e22 = tf.gradients(v1, y)[0]
    #     dot_e12 = (tf.gradients(v0, y)[0] + tf.gradients(v1, x)[0])
    #     return dot_e11, dot_e22, dot_e12

    def net_f_sig1(self, x, y, t):

        # E = self.E
        mu = self.mu
        rho = self.rho
        u0, u1, v0, v1, s11, s22, s12 = self.net_uv1(x, y, t)

        y_map = y / 1000
        E = 200 + 200 / (1.0 + tf.math.exp(-10.0 * (-y_map - 25)))
        # fig = plt.figure()
        # ax = fig.gca()
        # X = np.arange(-15, 15, 0.1)
        # Y = np.arange(-30, 0.0, 0.1)
        # X, Y = np.meshgrid(X, Y)
        # Z = 10 - 7.5 / (1.0 + np.exp(-100.0 * (Y + 15)))
        # cf = ax.scatter(X, Y, c=Z, cmap='rainbow',marker='o',s=2, vmin=0, vmax=10)
        # cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        # plt.show()

        # Strains rate, i.e. time derivative of strain
        dot_e11, dot_e22, dot_e12 = self.net_dot_e1(x, y, t)

        # Plane stress problem
        # sp11 = E / (1 - mu * mu) * e11 + E * mu / (1 - mu * mu) * e22
        # sp22 = E * mu / (1 - mu * mu) * e11 + E / (1 - mu * mu) * e22
        # sp12 = E / (2 * (1 + mu)) * e12

        f_v0 = tf.gradients(u0, t)[0]-v0
        f_v1 = tf.gradients(u1, t)[0]-v1

        # Plane strain problem
        coef = E/((1+mu)*(1-2*mu))
        dot_sp11 = coef * (1-mu) * dot_e11 + coef * mu * dot_e22
        dot_sp22 = coef * mu * dot_e11 + coef * (1-mu) * dot_e22
        dot_sp12 = E / (2 * (1 + mu)) * dot_e12

        dot_s11 = tf.gradients(s11, t)[0]
        dot_s22 = tf.gradients(s22, t)[0]
        dot_s12 = tf.gradients(s12, t)[0]

        # Cauchy stress
        f_s11 = dot_s11 - dot_sp11
        f_s12 = dot_s12 - dot_sp12
        f_s22 = dot_s22 - dot_sp22

        s11_1 = tf.gradients(s11, x)[0]
        s12_2 = tf.gradients(s12, y)[0]
        # u_t = tf.gradients(u, t)[0]
        v0_t = tf.gradients(v0, t)[0]

        s22_2 = tf.gradients(s22, y)[0]
        s12_1 = tf.gradients(s12, x)[0]
        # v_t = tf.gradients(v, t)[0]
        v1_t = tf.gradients(v1, t)[0]

        # f_u:=Sxx_x+Sxy_y-rho*u_tt
        f_x = s11_1/rho + s12_2/rho - v0_t
        f_y = s22_2/rho + s12_1/rho - v1_t

        return f_x, f_y, f_v0, f_v1, f_s11, f_s22, f_s12

    def net_f_sig2(self, x, y, t):

        # E = self.E
        mu = self.mu
        rho = self.rho
        u0, u1, v0, v1, s11, s22, s12 = self.net_uv2(x, y, t)

        y_map = y / 1000
        E = 200 + 200 / (1.0 + tf.math.exp(-10.0 * (-y_map - 25)))
        # fig = plt.figure()
        # ax = fig.gca()
        # X = np.arange(-15, 15, 0.1)
        # Y = np.arange(-30, 0.0, 0.1)
        # X, Y = np.meshgrid(X, Y)
        # Z = 10 - 7.5 / (1.0 + np.exp(-100.0 * (Y + 15)))
        # cf = ax.scatter(X, Y, c=Z, cmap='rainbow',marker='o',s=2, vmin=0, vmax=10)
        # cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        # plt.show()

        # Strains rate, i.e. time derivative of strain
        dot_e11, dot_e22, dot_e12 = self.net_dot_e2(x, y, t)

        # Plane stress problem
        # sp11 = E / (1 - mu * mu) * e11 + E * mu / (1 - mu * mu) * e22
        # sp22 = E * mu / (1 - mu * mu) * e11 + E / (1 - mu * mu) * e22
        # sp12 = E / (2 * (1 + mu)) * e12

        f_v0 = tf.gradients(u0, t)[0]-v0
        f_v1 = tf.gradients(u1, t)[0]-v1

        # Plane strain problem
        coef = E/((1+mu)*(1-2*mu))
        dot_sp11 = coef * (1-mu) * dot_e11 + coef * mu * dot_e22
        dot_sp22 = coef * mu * dot_e11 + coef * (1-mu) * dot_e22
        dot_sp12 = E / (2 * (1 + mu)) * dot_e12

        dot_s11 = tf.gradients(s11, t)[0]
        dot_s22 = tf.gradients(s22, t)[0]
        dot_s12 = tf.gradients(s12, t)[0]

        # Cauchy stress
        f_s11 = dot_s11 - dot_sp11
        f_s12 = dot_s12 - dot_sp12
        f_s22 = dot_s22 - dot_sp22

        s11_1 = tf.gradients(s11, x)[0]
        s12_2 = tf.gradients(s12, y)[0]
        # u_t = tf.gradients(u, t)[0]
        v0_t = tf.gradients(v0, t)[0]

        s22_2 = tf.gradients(s22, y)[0]
        s12_1 = tf.gradients(s12, x)[0]
        # v_t = tf.gradients(v, t)[0]
        v1_t = tf.gradients(v1, t)[0]

        # f_u:=Sxx_x+Sxy_y-rho*u_tt
        f_x = s11_1/rho + s12_2/rho - v0_t
        f_y = s22_2/rho + s12_1/rho - v1_t

        return f_x, f_y, f_v0, f_v1, f_s11, f_s22, f_s12

    # def net_f_sig3(self, x, y, t):
    #
    #     # E = self.E
    #     mu = self.mu
    #     rho = self.rho
    #     u0, u1, v0, v1, s11, s22, s12 = self.net_uv3(x, y, t)
    #
    #     y_map = y / 1000
    #     E = 4 * (50.0 - 0.20 * y_map + 24 * tf.math.exp(-(-y_map - 50) ** 2 / 1000))    # MPa
    #     # fig = plt.figure()
    #     # ax = fig.gca()
    #     # X = np.arange(-15, 15, 0.1)
    #     # Y = np.arange(-30, 0.0, 0.1)
    #     # X, Y = np.meshgrid(X, Y)
    #     # Z = 10 - 7.5 / (1.0 + np.exp(-100.0 * (Y + 15)))
    #     # cf = ax.scatter(X, Y, c=Z, cmap='rainbow',marker='o',s=2, vmin=0, vmax=10)
    #     # cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    #     # plt.show()
    #
    #     # Strains rate, i.e. time derivative of strain
    #     dot_e11, dot_e22, dot_e12 = self.net_dot_e3(x, y, t)
    #
    #     # Plane stress problem
    #     # sp11 = E / (1 - mu * mu) * e11 + E * mu / (1 - mu * mu) * e22
    #     # sp22 = E * mu / (1 - mu * mu) * e11 + E / (1 - mu * mu) * e22
    #     # sp12 = E / (2 * (1 + mu)) * e12
    #
    #     f_v0 = tf.gradients(u0, t)[0]-v0
    #     f_v1 = tf.gradients(u1, t)[0]-v1
    #
    #     # Plane strain problem
    #     coef = E/((1+mu)*(1-2*mu))
    #     dot_sp11 = coef * (1-mu) * dot_e11 + coef * mu * dot_e22
    #     dot_sp22 = coef * mu * dot_e11 + coef * (1-mu) * dot_e22
    #     dot_sp12 = E / (2 * (1 + mu)) * dot_e12
    #
    #     dot_s11 = tf.gradients(s11, t)[0]
    #     dot_s22 = tf.gradients(s22, t)[0]
    #     dot_s12 = tf.gradients(s12, t)[0]
    #
    #     # Cauchy stress
    #     f_s11 = dot_s11 - dot_sp11
    #     f_s12 = dot_s12 - dot_sp12
    #     f_s22 = dot_s22 - dot_sp22
    #
    #     s11_1 = tf.gradients(s11, x)[0]
    #     s12_2 = tf.gradients(s12, y)[0]
    #     # u_t = tf.gradients(u, t)[0]
    #     v0_t = tf.gradients(v0, t)[0]
    #
    #     s22_2 = tf.gradients(s22, y)[0]
    #     s12_1 = tf.gradients(s12, x)[0]
    #     # v_t = tf.gradients(v, t)[0]
    #     v1_t = tf.gradients(v1, t)[0]
    #
    #     # f_u:=Sxx_x+Sxy_y-rho*u_tt
    #     f_x = s11_1/rho + s12_2/rho - v0_t
    #     f_y = s22_2/rho + s12_1/rho - v1_t
    #
    #     return f_x, f_y, f_v0, f_v1, f_s11, f_s22, f_s12

    def callback(self, loss):
        self.count = self.count + 1
        print('{} th iterations, Loss: {}'.format(self.count, loss))

    def callback_E(self, loss_E):
        self.count = self.count + 1
        print('{} th iterations, Loss_E: {}'.format(self.count, loss_E))

    def train(self, iter, learning_rate, batch_num):

        loss_f_uv = []
        loss_f_s = []
        loss_IC = []
        loss_SRC = []
        loss = []

        # The collocation point is splited into partitions of batch_num，1 epoch for training

        tf_dict = {self.x_c1_tf: self.x_c1, self.y_c1_tf: self.y_c1, self.t_c1_tf: self.t_c1,
                   self.x_c2_tf: self.x_c2, self.y_c2_tf: self.y_c2, self.t_c2_tf: self.t_c2,
                   self.x_c3_tf: self.x_c3, self.y_c3_tf: self.y_c3, self.t_c3_tf: self.t_c3,
                   self.x_IC_tf: self.x_IC, self.y_IC_tf: self.y_IC, self.t_IC_tf: self.t_IC,
                   # self.u0_IC_tf: self.u0_IC, self.u1_IC_tf: self.u1_IC, self.v0_IC_tf: self.v0_IC, self.v1_IC_tf: self.v1_IC,
                   # self.s11_IC_tf: self.s11_IC, self.s22_IC_tf: self.s22_IC, self.s12_IC_tf: self.s12_IC,
                   self.x_SRC1_tf: self.x_SRC1, self.y_SRC1_tf: self.y_SRC1, self.t_SRC1_tf: self.t_SRC1, self.s22_SRC1_tf: self.s22_SRC1,
                   self.x_SRC2_tf: self.x_SRC2, self.y_SRC2_tf: self.y_SRC2, self.t_SRC2_tf: self.t_SRC2,
                   self.x_SRC3_tf: self.x_SRC3, self.y_SRC3_tf: self.y_SRC3, self.t_SRC3_tf: self.t_SRC3,
                   self.x_INTF1_tf: self.x_INTF1, self.y_INTF1_tf: self.y_INTF1, self.t_INTF1_tf: self.t_INTF1,
                   self.x_INTF2_tf: self.x_INTF2, self.y_INTF2_tf: self.y_INTF2, self.t_INTF2_tf: self.t_INTF2,
                   self.x_LW1_tf: self.x_LW1, self.y_LW1_tf: self.y_LW1, self.t_LW1_tf: self.t_LW1,
                   self.x_LW2_tf: self.x_LW2, self.y_LW2_tf: self.y_LW2, self.t_LW2_tf: self.t_LW2,
                   self.x_LW3_tf: self.x_LW3, self.y_LW3_tf: self.y_LW3, self.t_LW3_tf: self.t_LW3,
                   self.x_LF1_tf: self.x_LF1, self.y_LF1_tf: self.y_LF1, self.t_LF1_tf: self.t_LF1,
                   self.x_LF2_tf: self.x_LF2, self.y_LF2_tf: self.y_LF2, self.t_LF2_tf: self.t_LF2,
                   self.x_LF3_tf: self.x_LF3, self.y_LF3_tf: self.y_LF3, self.t_LF3_tf: self.t_LF3,
                   self.x_RT1_tf: self.x_RT1, self.y_RT1_tf: self.y_RT1, self.t_RT1_tf: self.t_RT1,
                   self.x_RT2_tf: self.x_RT2, self.y_RT2_tf: self.y_RT2, self.t_RT2_tf: self.t_RT2,
                   self.x_RT3_tf: self.x_RT3, self.y_RT3_tf: self.y_RT3, self.t_RT3_tf: self.t_RT3,
                   self.x_UP1_tf: self.x_UP1, self.y_UP1_tf: self.y_UP1, self.t_UP1_tf: self.t_UP1,
                   self.x_UP2_tf: self.x_UP2, self.y_UP2_tf: self.y_UP2, self.t_UP2_tf: self.t_UP2,
                   # self.x_xyE_tf: self.x_xyE, self.y_xyE_tf: self.y_xyE, self.E_xyE_tf: self.E_xyE,
                   self.learning_rate: learning_rate}

        for it in range(iter):
            self.sess.run(self.train_op_Adam, tf_dict)
            # Print
            if it % 10 == 0:
                loss_value = self.sess.run(self.loss, tf_dict)
                print('It: %d, Loss: %.3e' %
                      (it, loss_value))

        #     loss_f_uv.append(self.sess.run(self.loss_uv_f1, tf_dict))
        #     loss_f_s.append(self.sess.run(self.loss_f_s, tf_dict))
        #     loss_IC.append(self.sess.run(self.loss_IC, tf_dict))
        #     loss_SRC.append(self.sess.run(self.loss_SRC, tf_dict))
        #     loss.append(self.sess.run(self.loss, tf_dict))
        # return loss_f_uv, loss_f_s, loss_IC, loss_SRC, loss

    def train_bfgs(self):

        tf_dict = {self.x_c1_tf: self.x_c1, self.y_c1_tf: self.y_c1, self.t_c1_tf: self.t_c1,
                   self.x_c2_tf: self.x_c2, self.y_c2_tf: self.y_c2, self.t_c2_tf: self.t_c2,
                   self.x_c3_tf: self.x_c3, self.y_c3_tf: self.y_c3, self.t_c3_tf: self.t_c3,
                   self.x_IC_tf: self.x_IC, self.y_IC_tf: self.y_IC, self.t_IC_tf: self.t_IC,
                   # self.u0_IC_tf: self.u0_IC, self.u1_IC_tf: self.u1_IC, self.v0_IC_tf: self.v0_IC, self.v1_IC_tf: self.v1_IC,
                   # self.s11_IC_tf: self.s11_IC, self.s22_IC_tf: self.s22_IC, self.s12_IC_tf: self.s12_IC,
                   self.x_SRC1_tf: self.x_SRC1, self.y_SRC1_tf: self.y_SRC1, self.t_SRC1_tf: self.t_SRC1, self.s22_SRC1_tf: self.s22_SRC1,
                   self.x_SRC2_tf: self.x_SRC2, self.y_SRC2_tf: self.y_SRC2, self.t_SRC2_tf: self.t_SRC2,
                   self.x_SRC3_tf: self.x_SRC3, self.y_SRC3_tf: self.y_SRC3, self.t_SRC3_tf: self.t_SRC3,
                   self.x_INTF1_tf: self.x_INTF1, self.y_INTF1_tf: self.y_INTF1, self.t_INTF1_tf: self.t_INTF1,
                   self.x_INTF2_tf: self.x_INTF2, self.y_INTF2_tf: self.y_INTF2, self.t_INTF2_tf: self.t_INTF2,
                   self.x_LW1_tf: self.x_LW1, self.y_LW1_tf: self.y_LW1, self.t_LW1_tf: self.t_LW1,
                   self.x_LW2_tf: self.x_LW2, self.y_LW2_tf: self.y_LW2, self.t_LW2_tf: self.t_LW2,
                   self.x_LW3_tf: self.x_LW3, self.y_LW3_tf: self.y_LW3, self.t_LW3_tf: self.t_LW3,
                   self.x_LF1_tf: self.x_LF1, self.y_LF1_tf: self.y_LF1, self.t_LF1_tf: self.t_LF1,
                   self.x_LF2_tf: self.x_LF2, self.y_LF2_tf: self.y_LF2, self.t_LF2_tf: self.t_LF2,
                   self.x_LF3_tf: self.x_LF3, self.y_LF3_tf: self.y_LF3, self.t_LF3_tf: self.t_LF3,
                   self.x_RT1_tf: self.x_RT1, self.y_RT1_tf: self.y_RT1, self.t_RT1_tf: self.t_RT1,
                   self.x_RT2_tf: self.x_RT2, self.y_RT2_tf: self.y_RT2, self.t_RT2_tf: self.t_RT2,
                   self.x_RT3_tf: self.x_RT3, self.y_RT3_tf: self.y_RT3, self.t_RT3_tf: self.t_RT3,
                   self.x_UP1_tf: self.x_UP1, self.y_UP1_tf: self.y_UP1, self.t_UP1_tf: self.t_UP1,
                   self.x_UP2_tf: self.x_UP2, self.y_UP2_tf: self.y_UP2, self.t_UP2_tf: self.t_UP2}

        self.optimizer.minimize(self.sess,
                                feed_dict=tf_dict,
                                fetches=[self.loss],
                                loss_callback=self.callback)

    def part1_train_bfgs(self):

        tf_dict = {self.x_c1_tf: self.x_c1, self.y_c1_tf: self.y_c1, self.t_c1_tf: self.t_c1,
                   self.x_c2_tf: self.x_c2, self.y_c2_tf: self.y_c2, self.t_c2_tf: self.t_c2,
                   self.x_c3_tf: self.x_c3, self.y_c3_tf: self.y_c3, self.t_c3_tf: self.t_c3,
                   self.x_IC_tf: self.x_IC, self.y_IC_tf: self.y_IC, self.t_IC_tf: self.t_IC,
                   # self.u0_IC_tf: self.u0_IC, self.u1_IC_tf: self.u1_IC, self.v0_IC_tf: self.v0_IC, self.v1_IC_tf: self.v1_IC,
                   # self.s11_IC_tf: self.s11_IC, self.s22_IC_tf: self.s22_IC, self.s12_IC_tf: self.s12_IC,
                   self.x_SRC1_tf: self.x_SRC1, self.y_SRC1_tf: self.y_SRC1, self.t_SRC1_tf: self.t_SRC1, self.s22_SRC1_tf: self.s22_SRC1,
                   self.x_SRC2_tf: self.x_SRC2, self.y_SRC2_tf: self.y_SRC2, self.t_SRC2_tf: self.t_SRC2,
                   self.x_SRC3_tf: self.x_SRC3, self.y_SRC3_tf: self.y_SRC3, self.t_SRC3_tf: self.t_SRC3,
                   self.x_INTF1_tf: self.x_INTF1, self.y_INTF1_tf: self.y_INTF1, self.t_INTF1_tf: self.t_INTF1,
                   self.x_INTF2_tf: self.x_INTF2, self.y_INTF2_tf: self.y_INTF2, self.t_INTF2_tf: self.t_INTF2,
                   self.x_LW1_tf: self.x_LW1, self.y_LW1_tf: self.y_LW1, self.t_LW1_tf: self.t_LW1,
                   self.x_LW2_tf: self.x_LW2, self.y_LW2_tf: self.y_LW2, self.t_LW2_tf: self.t_LW2,
                   self.x_LW3_tf: self.x_LW3, self.y_LW3_tf: self.y_LW3, self.t_LW3_tf: self.t_LW3,
                   self.x_LF1_tf: self.x_LF1, self.y_LF1_tf: self.y_LF1, self.t_LF1_tf: self.t_LF1,
                   self.x_LF2_tf: self.x_LF2, self.y_LF2_tf: self.y_LF2, self.t_LF2_tf: self.t_LF2,
                   self.x_LF3_tf: self.x_LF3, self.y_LF3_tf: self.y_LF3, self.t_LF3_tf: self.t_LF3,
                   self.x_RT1_tf: self.x_RT1, self.y_RT1_tf: self.y_RT1, self.t_RT1_tf: self.t_RT1,
                   self.x_RT2_tf: self.x_RT2, self.y_RT2_tf: self.y_RT2, self.t_RT2_tf: self.t_RT2,
                   self.x_RT3_tf: self.x_RT3, self.y_RT3_tf: self.y_RT3, self.t_RT3_tf: self.t_RT3,
                   self.x_UP1_tf: self.x_UP1, self.y_UP1_tf: self.y_UP1, self.t_UP1_tf: self.t_UP1,
                   self.x_UP2_tf: self.x_UP2, self.y_UP2_tf: self.y_UP2, self.t_UP2_tf: self.t_UP2}

        self.optimizer_part1.minimize(self.sess,
                                    feed_dict=tf_dict,
                                    fetches=[self.loss1],
                                    loss_callback=self.callback)

    def part2_train_bfgs(self):

        tf_dict = {self.x_c1_tf: self.x_c1, self.y_c1_tf: self.y_c1, self.t_c1_tf: self.t_c1,
                   self.x_c2_tf: self.x_c2, self.y_c2_tf: self.y_c2, self.t_c2_tf: self.t_c2,
                   self.x_c3_tf: self.x_c3, self.y_c3_tf: self.y_c3, self.t_c3_tf: self.t_c3,
                   self.x_IC_tf: self.x_IC, self.y_IC_tf: self.y_IC, self.t_IC_tf: self.t_IC,
                   # self.u0_IC_tf: self.u0_IC, self.u1_IC_tf: self.u1_IC, self.v0_IC_tf: self.v0_IC, self.v1_IC_tf: self.v1_IC,
                   # self.s11_IC_tf: self.s11_IC, self.s22_IC_tf: self.s22_IC, self.s12_IC_tf: self.s12_IC,
                   self.x_SRC1_tf: self.x_SRC1, self.y_SRC1_tf: self.y_SRC1, self.t_SRC1_tf: self.t_SRC1, self.s22_SRC1_tf: self.s22_SRC1,
                   self.x_SRC2_tf: self.x_SRC2, self.y_SRC2_tf: self.y_SRC2, self.t_SRC2_tf: self.t_SRC2,
                   self.x_SRC3_tf: self.x_SRC3, self.y_SRC3_tf: self.y_SRC3, self.t_SRC3_tf: self.t_SRC3,
                   self.x_INTF1_tf: self.x_INTF1, self.y_INTF1_tf: self.y_INTF1, self.t_INTF1_tf: self.t_INTF1,
                   self.x_INTF2_tf: self.x_INTF2, self.y_INTF2_tf: self.y_INTF2, self.t_INTF2_tf: self.t_INTF2,
                   self.x_LW1_tf: self.x_LW1, self.y_LW1_tf: self.y_LW1, self.t_LW1_tf: self.t_LW1,
                   self.x_LW2_tf: self.x_LW2, self.y_LW2_tf: self.y_LW2, self.t_LW2_tf: self.t_LW2,
                   self.x_LW3_tf: self.x_LW3, self.y_LW3_tf: self.y_LW3, self.t_LW3_tf: self.t_LW3,
                   self.x_LF1_tf: self.x_LF1, self.y_LF1_tf: self.y_LF1, self.t_LF1_tf: self.t_LF1,
                   self.x_LF2_tf: self.x_LF2, self.y_LF2_tf: self.y_LF2, self.t_LF2_tf: self.t_LF2,
                   self.x_LF3_tf: self.x_LF3, self.y_LF3_tf: self.y_LF3, self.t_LF3_tf: self.t_LF3,
                   self.x_RT1_tf: self.x_RT1, self.y_RT1_tf: self.y_RT1, self.t_RT1_tf: self.t_RT1,
                   self.x_RT2_tf: self.x_RT2, self.y_RT2_tf: self.y_RT2, self.t_RT2_tf: self.t_RT2,
                   self.x_RT3_tf: self.x_RT3, self.y_RT3_tf: self.y_RT3, self.t_RT3_tf: self.t_RT3,
                   self.x_UP1_tf: self.x_UP1, self.y_UP1_tf: self.y_UP1, self.t_UP1_tf: self.t_UP1,
                   self.x_UP2_tf: self.x_UP2, self.y_UP2_tf: self.y_UP2, self.t_UP2_tf: self.t_UP2}

        self.optimizer_part2.minimize(self.sess,
                                    feed_dict=tf_dict,
                                    fetches=[self.loss2],
                                    loss_callback=self.callback)


    def predict1(self, x_star, y_star, t_star):
        u0_star = self.sess.run(self.u0_pred1, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        u1_star = self.sess.run(self.u1_pred1, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        v0_star = self.sess.run(self.v0_pred1, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        v1_star = self.sess.run(self.v1_pred1, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        s11_star = self.sess.run(self.s11_pred1, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        s22_star = self.sess.run(self.s22_pred1, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        s12_star = self.sess.run(self.s12_pred1, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        return u0_star, u1_star, v0_star, v1_star, s11_star, s22_star, s12_star

    def predict2(self, x_star, y_star, t_star):
        u0_star = self.sess.run(self.u0_pred2, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        u1_star = self.sess.run(self.u1_pred2, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        v0_star = self.sess.run(self.v0_pred2, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        v1_star = self.sess.run(self.v1_pred2, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        s11_star = self.sess.run(self.s11_pred2, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        s22_star = self.sess.run(self.s22_pred2, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        s12_star = self.sess.run(self.s12_pred2, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
        return u0_star, u1_star, v0_star, v1_star, s11_star, s22_star, s12_star

    # def predict3(self, x_star, y_star, t_star):
    #     u0_star = self.sess.run(self.u0_pred3, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
    #     u1_star = self.sess.run(self.u1_pred3, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
    #     v0_star = self.sess.run(self.v0_pred3, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
    #     v1_star = self.sess.run(self.v1_pred3, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
    #     s11_star = self.sess.run(self.s11_pred3, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
    #     s22_star = self.sess.run(self.s22_pred3, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
    #     s12_star = self.sess.run(self.s12_pred3, {self.x_tf: x_star, self.y_tf: y_star, self.t_tf: t_star})
    #     return u0_star, u1_star, v0_star, v1_star, s11_star, s22_star, s12_star

    def getloss(self):  # To be updated

        tf_dict = {self.x_c1_tf: self.x_c1, self.y_c1_tf: self.y_c1, self.t_c1_tf: self.t_c1,
                   self.x_c2_tf: self.x_c2, self.y_c2_tf: self.y_c2, self.t_c2_tf: self.t_c2,
                   self.x_c3_tf: self.x_c3, self.y_c3_tf: self.y_c3, self.t_c3_tf: self.t_c3,
                   self.x_IC_tf: self.x_IC, self.y_IC_tf: self.y_IC, self.t_IC_tf: self.t_IC,
                   # self.u0_IC_tf: self.u0_IC, self.u1_IC_tf: self.u1_IC, self.v0_IC_tf: self.v0_IC, self.v1_IC_tf: self.v1_IC,
                   # self.s11_IC_tf: self.s11_IC, self.s22_IC_tf: self.s22_IC, self.s12_IC_tf: self.s12_IC,
                   self.x_SRC1_tf: self.x_SRC1, self.y_SRC1_tf: self.y_SRC1, self.t_SRC1_tf: self.t_SRC1, self.s22_SRC1_tf: self.s22_SRC1,
                   self.x_SRC2_tf: self.x_SRC2, self.y_SRC2_tf: self.y_SRC2, self.t_SRC2_tf: self.t_SRC2,
                   self.x_SRC3_tf: self.x_SRC3, self.y_SRC3_tf: self.y_SRC3, self.t_SRC3_tf: self.t_SRC3,
                   self.x_INTF1_tf: self.x_INTF1, self.y_INTF1_tf: self.y_INTF1, self.t_INTF1_tf: self.t_INTF1,
                   self.x_INTF2_tf: self.x_INTF2, self.y_INTF2_tf: self.y_INTF2, self.t_INTF2_tf: self.t_INTF2,
                   self.x_LW1_tf: self.x_LW1, self.y_LW1_tf: self.y_LW1, self.t_LW1_tf: self.t_LW1,
                   self.x_LW2_tf: self.x_LW2, self.y_LW2_tf: self.y_LW2, self.t_LW2_tf: self.t_LW2,
                   self.x_LW3_tf: self.x_LW3, self.y_LW3_tf: self.y_LW3, self.t_LW3_tf: self.t_LW3,
                   self.x_LF1_tf: self.x_LF1, self.y_LF1_tf: self.y_LF1, self.t_LF1_tf: self.t_LF1,
                   self.x_LF2_tf: self.x_LF2, self.y_LF2_tf: self.y_LF2, self.t_LF2_tf: self.t_LF2,
                   self.x_LF3_tf: self.x_LF3, self.y_LF3_tf: self.y_LF3, self.t_LF3_tf: self.t_LF3,
                   self.x_RT1_tf: self.x_RT1, self.y_RT1_tf: self.y_RT1, self.t_RT1_tf: self.t_RT1,
                   self.x_RT2_tf: self.x_RT2, self.y_RT2_tf: self.y_RT2, self.t_RT2_tf: self.t_RT2,
                   self.x_RT3_tf: self.x_RT3, self.y_RT3_tf: self.y_RT3, self.t_RT3_tf: self.t_RT3,
                   self.x_UP1_tf: self.x_UP1, self.y_UP1_tf: self.y_UP1, self.t_UP1_tf: self.t_UP1,
                   self.x_UP2_tf: self.x_UP2, self.y_UP2_tf: self.y_UP2, self.t_UP2_tf: self.t_UP2}

        loss_uv_f1 = self.sess.run(self.loss_uv_f1, tf_dict)
        loss_vel_f1 = self.sess.run(self.loss_vel_f1, tf_dict)
        loss_s_f1 = self.sess.run(self.loss_s_f1, tf_dict)
        # loss_IC = self.sess.run(self.loss_IC, tf_dict)
        loss_SRC1 = self.sess.run(self.loss_SRC1, tf_dict)
        loss_NB1 = self.sess.run(self.loss_NB1, tf_dict)
        loss_uv_f2 = self.sess.run(self.loss_uv_f2, tf_dict)
        loss_vel_f2 = self.sess.run(self.loss_vel_f2, tf_dict)
        loss_s_f2 = self.sess.run(self.loss_s_f2, tf_dict)
        # loss_IC = self.sess.run(self.loss_IC, tf_dict)
        loss_SRC2 = self.sess.run(self.loss_SRC2, tf_dict)
        loss_NB2 = self.sess.run(self.loss_NB2, tf_dict)
        # loss_NBC_LF = self.sess.run(self.loss_NBC_LF_2nd, tf_dict)
        # loss_NBC_RT = self.sess.run(self.loss_NBC_RT_2nd, tf_dict)
        # loss_NBC_LW = self.sess.run(self.loss_NBC_LW_2nd, tf_dict)
        print('loss_uv_f1:', loss_uv_f1)
        print('loss_vel_f1:', loss_vel_f1)
        print('loss_s_f1:', loss_s_f1)
        print('loss_SRC1:', loss_SRC1)
        print('loss_NB1:', loss_NB1)
        print('loss_uv_f2:', loss_uv_f2)
        print('loss_vel_f2:', loss_vel_f2)
        print('loss_s_f2:', loss_s_f2)
        print('loss_SRC2:', loss_SRC2)
        print('loss_NB2:', loss_NB2)
        # # print('loss_NB:', loss_NB)
        # print('loss_NBC_LF:',loss_NBC_LF)
        # print('loss_NBC_RT:',loss_NBC_RT)
        # print('loss_NBC_LW:', loss_NBC_LW)

        loss1 = self.sess.run(self.loss1, tf_dict)
        loss2 = self.sess.run(self.loss2, tf_dict)
        # loss3 = self.sess.run(self.loss3, tf_dict)
        loss = self.sess.run(self.loss, tf_dict)
        loss_INTF1 = self.sess.run(self.loss_INTF1, tf_dict)
        # loss_INTF2 = self.sess.run(self.loss_INTF2, tf_dict)
        loss_IC = self.sess.run(self.loss_IC, tf_dict)
        print('loss:', loss)
        print('loss1:', loss1)
        print('loss2:', loss2)
        # print('loss3:', loss3)
        print('loss_INTF1:', loss_INTF1)
        # print('loss_INTF2:', loss_INTF2)
        print('loss_IC:', loss_IC)

def preprocess(dir):
    # dir: directory of training data
    data = scipy.io.loadmat(dir)

    X = data['x']
    Y = data['y']
    U0 = data['u0']
    U1 = data['u1']
    UA = data['uamp']
    V0 = data['v0']
    V1 = data['v1']
    VA = data['vamp']
    S11 = data['s11']
    S22 = data['s22']
    S12 = data['s12']
    Mis = data['Mises']

    x_star = X.flatten()[:, None]
    y_star = Y.flatten()[:, None]
    u0_star = U0.flatten()[:, None]
    u1_star = U1.flatten()[:, None]
    ua_star = UA.flatten()[:, None]
    v0_star = V0.flatten()[:, None]
    v1_star = V1.flatten()[:, None]
    va_star = VA.flatten()[:, None]
    s11_star = S11.flatten()[:, None]
    s22_star = S22.flatten()[:, None]
    s12_star = S12.flatten()[:, None]
    mis_star = Mis.flatten()[:, None]
    return x_star, y_star, u0_star, u1_star, ua_star, v0_star, v1_star, va_star, s11_star, s22_star, s12_star, mis_star

import matplotlib.colors as colors
def truncate_colormap(cmap, minval=0.0, maxval=1.0, n=100):
    new_cmap = colors.LinearSegmentedColormap.from_list(
        'trunc({n},{a:.2f},{b:.2f})'.format(n=cmap.name, a=minval, b=maxval),
        cmap(np.linspace(minval, maxval, n)))
    return new_cmap
cmap = plt.get_cmap('seismic')
new_cmap = truncate_colormap(cmap, 0.5, 1.0)

def postProcess(xmin, xmax, ymin, ymax, field=[], s=12, num=0):
    ''' num: Number of time step
    '''
    [x_star, y_star, u0_star, u1_star, ua_star, v0_star, v1_star, va_star, s11_star, s22_star, s12_star, _] = preprocess(
        '../../FEM_result/Rectangular_400x200_2layers_RW_15HZ/ProbeData-' + str(10*num) + '.mat')
    x_star = (x_star - 125)*1000  # [150, 250] to [-50,000, 50,000]
    y_star = (y_star - 150)*1000
    s11_star = s11_star/1000000   # Pa to MPa
    s22_star = s22_star/1000000
    s12_star = s12_star/1000000
    [x_pred, y_pred, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred] = field
    # ua_pred = (u0_pred ** 2 + u1_pred ** 2) ** 0.5
    va_pred = (v0_pred ** 2 + v1_pred ** 2) ** 0.5
    fig, ax = plt.subplots(nrows=2, ncols=3, figsize=(14, 9))
    fig.subplots_adjust(hspace=0.25, wspace=0.07)
    ######
    cf = ax[0, 0].scatter(x_pred, y_pred, c=v0_pred, alpha=0.9, edgecolors='none', cmap='seismic', marker='o', s=s, vmin=-0.8, vmax=0.8)
    ax[0, 0].axis('square')
    ax[0, 0].set_xticks([])
    ax[0, 0].set_yticks([])
    ax[0, 0].set_xlim([xmin, xmax])
    ax[0, 0].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[0, 0].set_title(r'$v_0$-PINN', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.8, 0.8, 5), orientation='horizontal', ax=ax[0, 0], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    ##########
    cf = ax[1, 0].scatter(x_star, y_star, c=v0_star, alpha=0.9, edgecolors='none', cmap='seismic', marker='o', s=s, vmin=-0.8, vmax=0.8)
    ax[1, 0].axis('square')
    ax[1, 0].set_xticks([])
    ax[1, 0].set_yticks([])
    ax[1, 0].set_xlim([xmin, xmax])
    ax[1, 0].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[1, 0].set_title(r'$v_0$-FEM', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.8, 0.8, 5), orientation='horizontal', ax=ax[1, 0], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    #######
    cf = ax[0, 1].scatter(x_pred, y_pred, c=v1_pred, alpha=0.9, edgecolors='none', cmap='seismic', marker='o', s=s, vmin=-0.8, vmax=0.8)
    ax[0, 1].axis('square')
    ax[0, 1].set_xticks([])
    ax[0, 1].set_yticks([])
    ax[0, 1].set_xlim([xmin, xmax])
    ax[0, 1].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[0, 1].set_title(r'$v_1$-PINN', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.8, 0.8, 5), orientation='horizontal', ax=ax[0, 1], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    #####
    cf = ax[1, 1].scatter(x_star, y_star, c=v1_star, alpha=0.9, edgecolors='none', cmap='seismic', marker='o', s=s, vmin=-0.8, vmax=0.8)
    ax[1, 1].axis('square')
    ax[1, 1].set_xticks([])
    ax[1, 1].set_yticks([])
    ax[1, 1].set_xlim([xmin, xmax])
    ax[1, 1].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[1, 1].set_title(r'$v_1$-FEM', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.8, 0.8, 5), orientation='horizontal', ax=ax[1, 1], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    #####
    cf = ax[0, 2].scatter(x_pred, y_pred, c=va_pred, alpha=0.9, edgecolors='none', cmap=new_cmap, marker='o', s=s, vmin=0, vmax=0.8)
    ax[0, 2].axis('square')
    ax[0, 2].set_xticks([])
    ax[0, 2].set_yticks([])
    ax[0, 2].set_xlim([xmin, xmax])
    ax[0, 2].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[0, 2].set_title('Mag.-PINN', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(0, 0.8, 5), orientation='horizontal', ax=ax[0, 2], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    #####
    cf = ax[1, 2].scatter(x_star, y_star, c=va_star, alpha=0.9, edgecolors='none', cmap=new_cmap, marker='o', s=s, vmin=0, vmax=0.8)
    ax[1, 2].axis('square')
    ax[1, 2].set_xticks([])
    ax[1, 2].set_yticks([])
    ax[1, 2].set_xlim([xmin, xmax])
    ax[1, 2].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[1, 2].set_title('Mag.-FEM', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(0, 0.8, 5), orientation='horizontal', ax=ax[1, 2], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    #####
    # plt.draw()
    plt.savefig('./output/vel_comparison_'+str(num).zfill(3)+'.png',dpi=200)
    plt.close('all')
    #####
    # fig, ax = plt.subplots(nrows=2, ncols=3, figsize=(14, 9))
    # fig.subplots_adjust(hspace=0.25, wspace=0.07)
    # ######
    # cf = ax[0, 0].scatter(x_pred, y_pred, c=u0_pred, alpha=0.9, edgecolors='none', cmap='seismic', marker='o', s=s, vmin=-15, vmax=15)
    # ax[0, 0].axis('square')
    # ax[0, 0].set_xticks([])
    # ax[0, 0].set_yticks([])
    # ax[0, 0].set_xlim([xmin, xmax])
    # ax[0, 0].set_ylim([ymin, ymax])
    # # cf.cmap.set_under('whitesmoke')
    # # cf.cmap.set_over('black')
    # ax[0, 0].set_title(r'$u_0$-PINN', fontsize=22)
    # cbar = fig.colorbar(cf, orientation='horizontal', ax=ax[0, 0], fraction=0.046, pad=0.04)
    # cbar.ax.tick_params(labelsize=18)
    # ##########
    # # cf = ax[1, 0].scatter(x_star, y_star, c=u0_star, alpha=0.9, edgecolors='none', cmap='seismic', marker='o', s=s, vmin=-15, vmax=15)
    # # ax[1, 0].axis('square')
    # # ax[1, 0].set_xticks([])
    # # ax[1, 0].set_yticks([])
    # # ax[1, 0].set_xlim([xmin, xmax])
    # # ax[1, 0].set_ylim([ymin, ymax])
    # # # cf.cmap.set_under('whitesmoke')
    # # # cf.cmap.set_over('black')
    # # ax[1, 0].set_title(r'$u_0$-FEM', fontsize=22)
    # # cbar = fig.colorbar(cf, orientation='horizontal', ax=ax[1, 0], fraction=0.046, pad=0.04)
    # # cbar.ax.tick_params(labelsize=18)
    # #######
    # cf = ax[0, 1].scatter(x_pred, y_pred, c=u1_pred, alpha=0.9, edgecolors='none', cmap='seismic', marker='o', s=s, vmin=-15, vmax=15)
    # ax[0, 1].axis('square')
    # ax[0, 1].set_xticks([])
    # ax[0, 1].set_yticks([])
    # ax[0, 1].set_xlim([xmin, xmax])
    # ax[0, 1].set_ylim([ymin, ymax])
    # # cf.cmap.set_under('whitesmoke')
    # # cf.cmap.set_over('black')
    # ax[0, 1].set_title(r'$u_1$-PINN', fontsize=22)
    # cbar = fig.colorbar(cf, orientation='horizontal', ax=ax[0, 1], fraction=0.046, pad=0.04)
    # cbar.ax.tick_params(labelsize=18)
    # #####
    # # cf = ax[1, 1].scatter(x_star, y_star, c=u1_star, alpha=0.9, edgecolors='none', cmap='seismic', marker='o', s=s, vmin=-15, vmax=15)
    # # ax[1, 1].axis('square')
    # # ax[1, 1].set_xticks([])
    # # ax[1, 1].set_yticks([])
    # # ax[1, 1].set_xlim([xmin, xmax])
    # # ax[1, 1].set_ylim([ymin, ymax])
    # # # cf.cmap.set_under('whitesmoke')
    # # # cf.cmap.set_over('black')
    # # ax[1, 1].set_title(r'$u_1$-FEM', fontsize=22)
    # # cbar = fig.colorbar(cf, orientation='horizontal', ax=ax[1, 1], fraction=0.046, pad=0.04)
    # # cbar.ax.tick_params(labelsize=18)
    # #####
    # cf = ax[0, 2].scatter(x_pred, y_pred, c=ua_pred, alpha=0.9, edgecolors='none', cmap=new_cmap, marker='o', s=s, vmin=0, vmax=15)
    # ax[0, 2].axis('square')
    # ax[0, 2].set_xticks([])
    # ax[0, 2].set_yticks([])
    # ax[0, 2].set_xlim([xmin, xmax])
    # ax[0, 2].set_ylim([ymin, ymax])
    # # cf.cmap.set_under('whitesmoke')
    # # cf.cmap.set_over('black')
    # ax[0, 2].set_title('Mag.-PINN', fontsize=22)
    # cbar = fig.colorbar(cf, orientation='horizontal', ax=ax[0, 2], fraction=0.046, pad=0.04)
    # cbar.ax.tick_params(labelsize=18)
    # #####
    # # cf = ax[1, 2].scatter(x_star, y_star, c=ua_star, alpha=0.9, edgecolors='none', cmap=new_cmap, marker='o', s=s, vmin=0, vmax=15)
    # # ax[1, 2].axis('square')
    # # ax[1, 2].set_xticks([])
    # # ax[1, 2].set_yticks([])
    # # ax[1, 2].set_xlim([xmin, xmax])
    # # ax[1, 2].set_ylim([ymin, ymax])
    # # # cf.cmap.set_under('whitesmoke')
    # # # cf.cmap.set_over('black')
    # # ax[1, 2].set_title('Mag.-FEM', fontsize=22)
    # # cbar = fig.colorbar(cf, orientation='horizontal', ax=ax[1, 2], fraction=0.046, pad=0.04)
    # # cbar.ax.tick_params(labelsize=18)
    # #####
    # # plt.draw()
    # plt.savefig('./output/disp_comparison_'+str(num).zfill(3)+'.png',dpi=200)
    # plt.close('all')
    #####
    # Plot predicted stress
    fig, ax = plt.subplots(nrows=2, ncols=3, figsize=(14, 9))
    fig.subplots_adjust(hspace=0.25, wspace=0.07)
    cf = ax[0, 0].scatter(x_pred, y_pred, c=s11_pred, alpha=0.9, edgecolors='none', marker='o', cmap='seismic', s=s, vmin=-0.8, vmax=0.8)
    ax[0, 0].axis('square')
    ax[0, 0].set_xticks([])
    ax[0, 0].set_yticks([])
    ax[0, 0].set_xlim([xmin, xmax])
    ax[0, 0].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[0, 0].set_title(r'$\sigma_{11}$-PINN', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.8, 0.8, 5), orientation='horizontal', ax=ax[0, 0], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    #####
    cf = ax[1, 0].scatter(x_star, y_star, c=s11_star, alpha=0.9, edgecolors='none', marker='o', cmap='seismic', s=s, vmin=-0.8, vmax=0.8)
    ax[1, 0].axis('square')
    ax[1, 0].set_xticks([])
    ax[1, 0].set_yticks([])
    ax[1, 0].set_xlim([xmin, xmax])
    ax[1, 0].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[1, 0].set_title(r'$\sigma_{11}$-FEM', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.8, 0.8, 5), orientation='horizontal', ax=ax[1, 0], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    ######
    cf = ax[0, 1].scatter(x_pred, y_pred, c=s22_pred, alpha=0.7, edgecolors='none', marker='o', cmap='seismic', s=s, vmin=-0.8, vmax=0.8)
    ax[0, 1].axis('square')
    ax[0, 1].set_xticks([])
    ax[0, 1].set_yticks([])
    ax[0, 1].set_xlim([xmin, xmax])
    ax[0, 1].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[0, 1].set_title(r'$\sigma_{22}$-PINN', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.8, 0.8, 5), orientation='horizontal', ax=ax[0, 1], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    ######
    cf = ax[1, 1].scatter(x_star, y_star, c=s22_star, alpha=0.7, edgecolors='none', marker='o', cmap='seismic', s=s, vmin=-0.8, vmax=0.8)
    ax[1, 1].axis('square')
    ax[1, 1].set_xticks([])
    ax[1, 1].set_yticks([])
    ax[1, 1].set_xlim([xmin, xmax])
    ax[1, 1].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[1, 1].set_title(r'$\sigma_{22}$-FEM', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.8, 0.8, 5), orientation='horizontal', ax=ax[1, 1], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    ######
    cf = ax[0, 2].scatter(x_pred, y_pred, c=s12_pred, alpha=0.7, edgecolors='none', marker='o', cmap='seismic', s=s, vmin=-0.4, vmax=0.4)
    ax[0, 2].axis('square')
    ax[0, 2].set_xticks([])
    ax[0, 2].set_yticks([])
    ax[0, 2].set_xlim([xmin, xmax])
    ax[0, 2].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[0, 2].set_title(r'$\sigma_{12}$-PINN', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.4, 0.4, 5), orientation='horizontal', ax=ax[0, 2], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    #####
    cf = ax[1, 2].scatter(x_star, y_star, c=s12_star, alpha=0.7, edgecolors='none', marker='o', cmap='seismic', s=s, vmin=-0.4, vmax=0.4)
    ax[1, 2].axis('square')
    ax[1, 2].set_xticks([])
    ax[1, 2].set_yticks([])
    ax[1, 2].set_xlim([xmin, xmax])
    ax[1, 2].set_ylim([ymin, ymax])
    # cf.cmap.set_under('whitesmoke')
    # cf.cmap.set_over('black')
    # ax[1, 2].set_title(r'$\sigma_{12}$-FEM', fontsize=22)
    cbar = fig.colorbar(cf, ticks=np.linspace(-0.4, 0.4, 5), orientation='horizontal', ax=ax[1, 2], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=20)
    # plt.show()
    plt.savefig('./output/stress_comparison_'+str(num).zfill(3)+'.png',dpi=200)
    plt.close('all')

def generate_tri(showmsh=True, MIN_T=0, lcar=[500, 500, 1000, 1000]):

    geom = pygmsh.built_in.Geometry()
    xyz = np.array([[-25000, 0.0, 0.0],
                    [ 25000, 0.0, 0.0],
                    [ 25000, -50000, 0.0],
                    [-25000, -50000, 0.0]])
    # Draw a cross.
    poly = geom.add_polygon(xyz, lcar=lcar)

    mesh = pygmsh.generate_mesh(geom)
    node = mesh.points

    ######## in Windows #######
    if platform.system()=='Windows':
        element = mesh.cells['triangle']
    elif platform.system()=='Linux':
    ######## in Linux #########
        element = mesh.cells[-1].data
    else:
        raise ValueError('Unrecognized Operating System besides Windows and Linux.')

    if showmsh:
        fig, ax = plt.subplots()
        ax.set_aspect('equal')
        ax.triplot(node[:, 0], node[:, 1], element, 'go-', lw=1.0, markersize=0.5)
        ax.set_title('Triangular mesh')
        ax.set_xlabel('y/m')
        ax.set_ylabel('x/m')
        plt.show()

    # One point Gauss integration
    x_NODE = node[:,0]
    y_NODE = node[:,1]
    z_NODE = node[:,2] + MIN_T
    return x_NODE, y_NODE, z_NODE

def generate_tetra(showGeo=False, MIN_T=0, lcar=[900, 900, 2000, 2000]):

    geom = pygmsh.built_in.Geometry()
    xyz = np.array([[-25000, 0.0, 0.0],
                    [ 25000, 0.0, 0.0],
                    [ 25000, -50000, 0.0],
                    [-25000, -50000, 0.0]])
    # Draw a cross.
    poly = geom.add_polygon(xyz, lcar=lcar)

    axis = [0, 0, 20000]

    if showGeo:
        from matplotlib.patches import Polygon
        fig, ax = plt.subplots()
        ax.set_aspect('equal')
        ax.add_patch(Polygon(xyz[:,0:2], closed=True,
                          fill=True))
        ax.set_title('Quad mesh')
        ax.set_xlabel('x/m')
        ax.set_ylabel('y/m')
        ax.set_xlim(-2,2)
        ax.set_ylim(-2,2)
        plt.show()

    geom.extrude(
        poly,
        translation_axis=axis)

    mesh = pygmsh.generate_mesh(geom)
    node = mesh.points

    ######## in Windows #######
    if platform.system()=='Windows':
        element = mesh.cells['tetra']
    elif platform.system()=='Linux':
    ######## in Linux #########
        element = mesh.cells[-1].data
    else:
        raise ValueError('Unrecognized Operating System besides Windows and Linux.')

    # import meshio
    # meshio.write("./test.vtk", mesh)

    # Element node 1,2,3,4
    x1 = node[element[:,0],0]
    y1 = node[element[:,0],1]
    z1 = node[element[:,0],2]
    x2 = node[element[:,1],0]
    y2 = node[element[:,1],1]
    z2 = node[element[:,1],2]
    x3 = node[element[:,2],0]
    y3 = node[element[:,2],1]
    z3 = node[element[:,2],2]
    x4 = node[element[:,3],0]
    y4 = node[element[:,3],1]
    z4 = node[element[:,3],2]

    Jacb = np.array([[x2-x1, x3-x1, x4-x1],[y2-y1, y3-y1, y4-y1],[z2-z1, z3-z1,z4-z1]])  # 3*3*N
    Jacb = Jacb.transpose(2, 0, 1)
    detJ = np.linalg.det(Jacb)  # N*1

    # One point Gauss integration
    x_GAUS = (x1+x2+x3+x4)/4
    y_GAUS = (y1+y2+y3+y4)/4
    z_GAUS = (z1+z2+z3+z4)/4

    # Scale the Gauss point, x=[-50000, 50000], y=[-100000, 0], z=[0, 200]
    xmin, xmax = (np.min(x_GAUS), np.max(x_GAUS))
    ymin, ymax = (np.min(y_GAUS), np.max(y_GAUS))
    zmin, zmax = (np.min(z_GAUS), np.max(z_GAUS))

    x_GAUS = 2 * (x_GAUS - (xmin + xmax)/2)/(xmax - xmin) * 25000
    y_GAUS = 1 * (ymax - y_GAUS) / (ymax - ymin) * (-50000)
    z_GAUS = 1 * (z_GAUS - zmin) / (zmax - zmin) * (200) + MIN_T

    return x_GAUS, y_GAUS, z_GAUS, detJ

def gen_SRC_data(xmin=-5000, xmax=5000, MIN_T=0, showFLAG=False, refineFLAG=True):
    '''
    Args:
        xmin: xmin of the loading area
        xmax: xmax of the loading area
        xc: center of the loading area
        FLAG: if to show the loading surface
    return:
        samples with [x,y,t,xc,s22]
    '''
    ###### [-5, 5] m #######
    Fr = 15.0/1000  # ms
    ts = 100  # ms
    if refineFLAG:
        xx = np.linspace(xmin, xmax, 81)
        tt = np.concatenate((np.linspace(50, 150, 81), np.linspace(MIN_T, MIN_T+200, 131)))
        tt = tt[1:]
    else:
        xx = np.linspace(xmin, xmax, 81)
        tt = np.linspace(MIN_T, MIN_T+200, 91)
    x_SRC, t_SRC = np.meshgrid(xx, tt)
    y_SRC = x_SRC*0
    x_SRC = x_SRC.flatten()[:, None]
    y_SRC = y_SRC.flatten()[:, None]
    t_SRC = t_SRC.flatten()[:, None]
    amplitude = 2 *(1 - 2 * PI ** 2 * (t_SRC - ts) ** 2 * Fr**2) * np.exp(-PI ** 2 * (t_SRC - ts) ** 2 * Fr**2) * np.exp(-((x_SRC-0)/1800)**2)
    # Unit: MPa
    s22_SRC = -1*amplitude
    SRC = np.concatenate((x_SRC, y_SRC, t_SRC, s22_SRC, 0*t_SRC+0), 1)
    if showFLAG:
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(x_SRC, t_SRC, s22_SRC, marker='o', alpha=0.1, s=2, color='blue')
        ax.set_xlabel('X axis')
        ax.set_ylabel('T axis')
        ax.set_zlabel('S22 axis')
        plt.show()
    return SRC

def gen_NB_data(xmin=-5000, xmax=5000, MIN_T=0):
    UP_1 = np.array([-25000, 0, MIN_T]) + np.array([25000-5+xmin, 0, 200]) * lhs(3, 8000)
    UP_2 = np.array([xmax+5, 0, MIN_T]) + np.array([25000-xmax-5, 0, 200]) * lhs(3, 8000)
    UP = np.concatenate((UP_1, UP_2), 0)
    return UP

if __name__ == "__main__":

    ################Pre-train####################
    PI = np.pi
    MAX_T = 400  # ms

    # Domain bounds
    lb = np.array([-25000, -50000, 0.0])
    ub = np.array([ 25000,    0.0, 200])

    # Network configuration
    disp_layers1 = [3] + [16] + 3*[80] + [2]
    vel_layers1  = [3] + [16] + 3*[80] + [2]
    sig_layers1  = [3] + [24] + 3*[120] + [3]

    disp_layers2 = [3] + [16] + 3*[80] + [2]
    vel_layers2  = [3] + [16] + 3*[80] + [2]
    sig_layers2  = [3] + [24] + 3*[120] + [3]

    disp_layers3 = [3] + [16] + 3*[80] + [2]
    vel_layers3  = [3] + [16] + 3*[80] + [2]
    sig_layers3  = [3] + [24] + 3*[120] + [3]

    disp_layers = [disp_layers1, disp_layers2, disp_layers3]
    vel_layers = [vel_layers1, vel_layers2, vel_layers3]
    sig_layers = [sig_layers1, sig_layers2, sig_layers3]

    N_t = int(MAX_T/10+1)

    x_IC, y_IC, z_IC = generate_tri(showmsh=True)
    IC = np.concatenate((x_IC[:,None], y_IC[:,None], z_IC[:,None], 0*x_IC[:,None], 0*x_IC[:,None],
                        0*x_IC[:,None], 0*x_IC[:,None], 0*x_IC[:,None], 0*x_IC[:,None], 0*x_IC[:,None], ), axis=1)

    x_INTF1, y_INTF1, z_INTF1 = generate_tri(showmsh=True, MIN_T=200, lcar=[350, 350, 700, 700])
    INTF1 = np.concatenate((x_INTF1[:,None], y_INTF1[:,None], z_INTF1[:,None]), axis=1)

    x_INTF2, y_INTF2, z_INTF2 = generate_tri(showmsh=True, MIN_T=400)
    INTF2 = np.concatenate((x_INTF2[:,None], y_INTF2[:,None], z_INTF2[:,None]), axis=1)

    LW1 = [-25000, -50000,   0] + [50000, 0, 200] * lhs(3, 4000)
    LW2 = [-25000, -50000, 200] + [50000, 0, 200] * lhs(3, 4000)
    LW3 = [-25000, -50000, 400] + [50000, 0, 200] * lhs(3, 3000)

    LF1 = [-25000, -50000,   0] + [0, 50000, 200] * lhs(3, 4000)
    # LF1_ext = [-15,  -5, 0] + [0,  5, 2.0] * lhs(3, 1500)
    # LF1 = np.concatenate((LF1, LF1_ext), 0)
    LF2 = [-25000, -50000, 200] + [0, 50000, 200] * lhs(3, 4000)
    LF3 = [-25000, -50000, 400] + [0, 50000, 200] * lhs(3, 3000)

    RT1 = [ 25000, -50000,   0] + [0, 50000, 200] * lhs(3, 4000)
    # RT1_ext = [ 15,  -5, 0] + [0,  5, 2.0] * lhs(3, 1500)
    # RT1 = np.concatenate((RT1, RT1_ext), 0)
    RT2 = [ 25000, -50000, 200] + [0, 50000, 200] * lhs(3, 4000)
    RT3 = [ 25000, -50000, 400] + [0, 50000, 200] * lhs(3, 3000)

    # # Upper boundary point
    UP1 = gen_NB_data(xmin=-5000, xmax=5000, MIN_T=  0)
    UP2 = gen_NB_data(xmin=-5000, xmax=5000, MIN_T=200)

    # Collocation point
    x_GAUS_1, y_GAUS_1, z_GAUS_1, _ = generate_tetra(lcar=[800, 800, 1600, 1600], MIN_T=0)
    XYT_c_1 = np.concatenate((x_GAUS_1[:, None], y_GAUS_1[:, None], z_GAUS_1[:, None]), axis=1)
    XYT_c_ext1 = np.array([ -8000,  -8000,   0]) + np.array([16000,  8000, 200]) * lhs(3, 15000)
    XYT_c_ext2 = np.array([-25000, -30000,   0]) + np.array([50000, 30000, 200]) * lhs(3, 20000)
    XYT_c_1 = np.concatenate((XYT_c_1, XYT_c_ext1, XYT_c_ext2),axis=0)

    x_GAUS_2, y_GAUS_2, z_GAUS_2, _ = generate_tetra(lcar=[800, 800, 1300, 1300], MIN_T=200)
    XYT_c_2 = np.concatenate((x_GAUS_2[:, None], y_GAUS_2[:, None], z_GAUS_2[:, None]), axis=1)
    XYT_c_ext2 = np.array([-25000, -30000, 200]) + np.array([50000, 30000, 200]) * lhs(3, 80000)
    XYT_c_2 = np.concatenate((XYT_c_2, XYT_c_ext2),axis=0)
    # XYT_c_2 = np.concatenate((XYT_c_2, INTF), axis=0)

    x_GAUS_3, y_GAUS_3, z_GAUS_3, _ = generate_tetra(lcar=[1200, 1200, 2000, 2000], MIN_T=400)
    XYT_c_3 = np.concatenate((x_GAUS_3[:, None], y_GAUS_3[:, None], z_GAUS_3[:, None]), axis=1)

    # Visualize ALL the training points
    # from mpl_toolkits.mplot3d import Axes3D
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # # ax.set_aspect('equal')
    # ax.scatter(XYT_c_1[:,0:1], XYT_c_1[:,1:2], XYT_c_1[:,2:3], marker='o', alpha=0.2, s=2, color='blue')
    # ax.scatter(INTF1[:, 0:1], INTF1[:, 1:2], INTF1[:, 2:3], marker='o', alpha=0.4, color='red')
    # ax.scatter(XYT_c_2[:, 0:1], XYT_c_2[:, 1:2], XYT_c_2[:, 2:3], marker='o', alpha=0.2, s=2, color='green')
    # # ax.scatter(INTF2[:, 0:1], INTF2[:, 1:2], INTF2[:, 2:3], marker='o', alpha=0.4, color='red')
    # # ax.scatter(XYT_c_3[:, 0:1], XYT_c_3[:, 1:2], XYT_c_3[:, 2:3], marker='o', alpha=0.2, s=2, color='blue')
    # ax.scatter(IC[:, 0:1], IC[:, 1:2], IC[:, 2:3], marker='o', alpha=0.4, color='red')
    # ax.set_xlabel('X axis')
    # ax.set_ylabel('Y axis')
    # ax.set_zlabel('T axis')
    # # plt.savefig('col_pt.png', dpi=200)
    # # plt.close('all')
    # plt.show()

    SRC_1 = gen_SRC_data(MIN_T=  0, showFLAG=True, refineFLAG=True)
    SRC_2 = gen_SRC_data(MIN_T=200, showFLAG=True, refineFLAG=False)
    SRC_3 = gen_SRC_data(MIN_T=400, showFLAG=True, refineFLAG=False)

    # from mpl_toolkits.mplot3d import Axes3D
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # ax.scatter(x_SRC, t_SRC, s22_SRC, marker='o', alpha=0.1, s=2, color='blue')
    # ax.set_xlabel('X axis')
    # ax.set_ylabel('T axis')
    # ax.set_zlabel('S22 axis')
    # plt.show()

    # fig, ax = plt.subplots()
    # ax.set_aspect('equal')
    # # ax.scatter(XYT_c_1[:,0:1], XYT_c_1[:,1:2], marker='o', s=1, alpha=0.1 )
    # ax.scatter(XYT_c_2[:,0:1], XYT_c_2[:,1:2], marker='o', s=1, alpha=0.1 )
    # # ax.scatter(SRC_1[:, 0:1], SRC_1[:, 1:2], marker='o', alpha=0.2, color='red', s=3)
    # ax.scatter(SRC_2[:, 0:1], SRC_2[:, 1:2], marker='o', alpha=0.2, color='red', s=3)
    # # ax.scatter(INTF1[:, 0:1], INTF1[:, 1:2], marker='o', alpha=0.2, color='red', s=3)
    # # ax.scatter(IC[:, 0:1], IC[:, 1:2], marker='o', alpha=0.2, s=2)
    # plt.show()

    # Visualize ALL the training points
    # from mpl_toolkits.mplot3d import Axes3D
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # # ax.scatter(XYT_c_1[:,0:1], XYT_c_1[:,1:2], XYT_c_1[:,2:3], marker='o', alpha=0.1, s=2, color='blue')
    # # ax.scatter(XYT_c_2[:,0:1], XYT_c_2[:,1:2], XYT_c_2[:,2:3], marker='o', alpha=0.1, s=2, color='blue')
    # # ax.scatter(XYT_c_3[:,0:1], XYT_c_3[:,1:2], XYT_c_3[:,2:3], marker='o', alpha=0.1, s=2, color='blue')
    # # ax.scatter(SRC_1[:, 0:1], SRC_1[:, 1:2], SRC_1[:, 2:3], marker='o', alpha=0.3, s=2,color='red')
    # ax.scatter(SRC_2[:, 0:1], SRC_2[:, 1:2], SRC_2[:, 2:3], marker='o', alpha=0.3, s=2, color='pink')
    # # ax.scatter(SRC_3[:, 0:1], SRC_3[:, 1:2], SRC_3[:, 2:3], marker='o', alpha=0.3, s=2, color='red')
    # # ax.scatter(UP1[:, 0:1], UP1[:, 1:2], UP1[:, 2:3], marker='o', alpha=0.3, s=2, color='red')
    # ax.scatter(UP2[:, 0:1], UP2[:, 1:2], UP2[:, 2:3], marker='o', alpha=0.3, s=2, color='red')
    # # ax.scatter(LW1[:, 0:1], LW1[:, 1:2], LW1[:, 2:3], marker='o', alpha=0.2)
    # # ax.scatter(LF1[:, 0:1], LF1[:, 1:2], LF1[:, 2:3], marker='o', alpha=0.2)
    # # ax.scatter(RT1[:, 0:1], RT1[:, 1:2], RT1[:, 2:3], marker='o', alpha=0.2)
    # ax.scatter(LW2[:, 0:1], LW2[:, 1:2], LW2[:, 2:3], marker='o', alpha=0.2)
    # ax.scatter(LF2[:, 0:1], LF2[:, 1:2], LF2[:, 2:3], marker='o', alpha=0.2)
    # ax.scatter(RT2[:, 0:1], RT2[:, 1:2], RT2[:, 2:3], marker='o', alpha=0.2)
    # # ax.scatter(LW3[:, 0:1], LW3[:, 1:2], LW3[:, 2:3], marker='o', alpha=0.2)
    # # ax.scatter(LF3[:, 0:1], LF3[:, 1:2], LF3[:, 2:3], marker='o', alpha=0.2)
    # # ax.scatter(RT3[:, 0:1], RT3[:, 1:2], RT3[:, 2:3], marker='o', alpha=0.2)
    # # ax.scatter(IC[:, 0:1], IC[:, 1:2], IC[:, 2:3], marker='o', alpha=0.2)
    # ax.scatter(INTF1[:, 0:1], INTF1[:, 1:2], INTF1[:, 2:3], marker='o', alpha=0.2)
    # ax.set_xlabel('X axis')
    # ax.set_ylabel('Y axis')
    # ax.set_zlabel('T axis')
    # plt.show()

    # Shuffle the training data, only XYT_c is divided into batch
    # shuffle(XYT_c, SRC, IC, UP)

    with tf.device('/device:GPU:0'):

        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        session = tf.Session(config=config)

        Collo = [XYT_c_1, XYT_c_2, XYT_c_3]
        SRC = [SRC_1, SRC_2, SRC_3]
        LW = [LW1, LW2, LW3]
        RT = [RT1, RT2, RT3]
        LF = [LF1, LF2, LF3]
        UP = [UP1, UP2]
        INTF = [INTF1, INTF2]

        dispDir = ['./models/disp_NN#[0,200]ms_amp20_16+3x80_float64.pickle', './models/disp_NN#[200,400]ms_amp20_16+3x80_float64.pickle', './']
        velDir  = ['./models/vel_NN#[0,200]ms_amp20_16+3x80_float64.pickle',  './models/vel_NN#[200,400]ms_amp20_16+3x80_float64.pickle',  './']
        sigDir  = ['./models/sig_NN#[0,200]ms_amp20_24+3x120_float64.pickle', './models/sig_NN#[200,400]ms_amp20_24+3x120_float64.pickle', './']

        model = DeepHPM(Collo, SRC, INTF, IC, LW, UP, RT, LF, disp_layers, vel_layers, sig_layers, lb, ub,
                        velDir=velDir,
                        dispDir=dispDir,
                        sigDir=sigDir)
        # model = DeepHPM(Collo, SRC, INTF, IC, LW, RT, LF, xyE, disp_layers, vel_layers, sig_layers, E_layers, lb, ub,)
        print("--------------Initial loss---------------")
        model.getloss()


        # # Output result at each time step
        # x_star = np.linspace(-25000, 25000, 161)
        # y_star = np.linspace(-50000,     0, 161)
        # x_star, y_star = np.meshgrid(x_star, y_star)
        # x_star = x_star.flatten()[:, None]
        # y_star = y_star.flatten()[:, None]
        # x_star = x_star.flatten()[:, None]
        # y_star = y_star.flatten()[:, None]
        # shutil.rmtree('./output', ignore_errors=True)
        # os.makedirs('./output')
        # for i in range(N_t):
        #     cur_time = 0 + i*MAX_T/(N_t-1)
        #     t_star = x_star*0 + cur_time
        #     if cur_time<=200:
        #         _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict1(x_star, y_star, t_star)
        #     elif cur_time<400:
        #         _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict2(x_star, y_star, t_star)
        #     else:
        #         # _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict3(x_star, y_star, t_star)
        #         pass
        #     field = [x_star, y_star, t_star, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred]
        #     postProcess(xmin=-25000, xmax=25000, ymin=-50000, ymax=0, s=6, field=field, num=i)


        # loss_f_uv, loss_f_s, loss_IC, loss_SRC, loss = model.train(iter=20, learning_rate=1e-3, batch_num=1)
        start_time = time.time()
        # model.part1_train_bfgs()
        model.part2_train_bfgs()
        # model.train_bfgs()
        print("Finish training: --- %s seconds ---" % (time.time() - start_time))
        model.getloss()
        # # Output result at each time step
        # x_star = np.linspace(-25000, 25000, 161)
        # y_star = np.linspace(-50000,     0, 161)
        # x_star, y_star = np.meshgrid(x_star, y_star)
        # x_star = x_star.flatten()[:, None]
        # y_star = y_star.flatten()[:, None]
        # x_star = x_star.flatten()[:, None]
        # y_star = y_star.flatten()[:, None]
        # shutil.rmtree('./output', ignore_errors=True)
        # os.makedirs('./output')
        # for i in range(N_t):
        #     cur_time = 0 + i*MAX_T/(N_t-1)
        #     t_star = x_star*0 + cur_time
        #     if cur_time<200:
        #         _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict1(x_star, y_star, t_star)
        #     elif cur_time<400:
        #         _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict2(x_star, y_star, t_star)
        #     else:
        #         # _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict3(x_star, y_star, t_star)
        #         pass
        #     field = [x_star, y_star, t_star, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred]
        #     postProcess(xmin=-25000, xmax=25000, ymin=-50000, ymax=0, s=5, field=field, num=i)
        #
        #
        # start_time = time.time()
        # model.train_bfgs()
        # print("Finish simultaneous training: --- %s seconds ---" % (time.time() - start_time))

        ################End of pre-train####################
        model.save_NN_disp('./models/disp_NN#[0,200]ms_amp20_16+3x80_float64.pickle', FLAG=1)
        model.save_NN_vel('./models/vel_NN#[0,200]ms_amp20_16+3x80_float64.pickle', FLAG=1)
        model.save_NN_sig('./models/sig_NN#[0,200]ms_amp20_24+3x120_float64.pickle', FLAG=1)
        model.save_NN_disp('./models/disp_NN#[200,400]ms_amp20_16+3x80_float64.pickle', FLAG=2)
        model.save_NN_vel('./models/vel_NN#[200,400]ms_amp20_16+3x80_float64.pickle', FLAG=2)
        model.save_NN_sig('./models/sig_NN#[200,400]ms_amp20_24+3x120_float64.pickle', FLAG=2)
        # model.save_NN_disp('disp_NN#[7,10]s_amp20_5x60_float64.pickle', FLAG=3)
        # model.save_NN_vel('vel_NN#[7,10]s_amp20_5x60_float64.pickle', FLAG=3)
        # model.save_NN_sig('sig_NN#[7,10]s_amp20_5x90_float64.pickle', FLAG=3)

        # model.getloss()

        # t_probe = np.linspace(0, MAX_T, 401)
        # t_probe = t_probe.flatten()[:, None]
        # x_probe = np.zeros((t_probe.size, 1))
        # x_probe.fill(0)
        # y_probe = np.zeros((t_probe.size, 1))
        # y_probe.fill(-2)
        # u_probe, v_probe, _, _, _, _, _, _ = model.predict(x_probe, y_probe, t_probe)
        # amp_probe = (u_probe**2 + v_probe**2)**0.5
        # amp_true = np.sin(np.pi/6) * Amp * (2 * PI ** 2 * (t_probe - ts) ** 2 / tsh ** 2 - 1) * np.exp(
        #     -PI ** 2 * (t_probe - ts) ** 2 / tsh ** 2)
        # plt.scatter(t_probe, v_probe, marker='o', alpha=0.4, s=5)
        # plt.show()

        # Output result at each time step
        x_star = np.linspace(-25000, 25000, 161)
        y_star = np.linspace(-50000,     0, 161)
        x_star, y_star = np.meshgrid(x_star, y_star)
        x_star = x_star.flatten()[:, None]
        y_star = y_star.flatten()[:, None]
        x_star = x_star.flatten()[:, None]
        y_star = y_star.flatten()[:, None]
        shutil.rmtree('./output', ignore_errors=True)
        os.makedirs('./output')
        for i in range(N_t):
            cur_time = 0 + i*MAX_T/(N_t-1)
            t_star = x_star*0 + cur_time
            if cur_time<=200:
                _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict1(x_star, y_star, t_star)
            elif cur_time<400:
                _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict2(x_star, y_star, t_star)
            else:
                # _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict3(x_star, y_star, t_star)
                pass
            field = [x_star, y_star, t_star, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred]
            postProcess(xmin=-25000, xmax=25000, ymin=-50000, ymax=0, s=6, field=field, num=i)


        ########### Plot the surface distribution ############
        from matplotlib import rc
        rc('text', usetex=False)
        rc('legend', fontsize=17)

        shutil.rmtree('./waveheight', ignore_errors=True)
        os.makedirs('./waveheight')
        for i in range(0, N_t):
            cur_time = 0 + i * MAX_T / (N_t - 1)
            x_pred = np.linspace(-25000, 25000, 201)
            x_pred = x_pred.flatten()[:, None]
            y_pred = x_pred*0
            t_pred = x_pred*0 + cur_time
            if cur_time<=200:
                _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict1(x_pred, y_pred, t_pred)
            elif cur_time<400:
                _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict2(x_pred, y_pred, t_pred)
            else:
                # _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict3(x_star, y_star, t_star)
                pass
            [x_star, y_star, _, _, _, v0_star, v1_star, va_star, s11_star, s22_star, s12_star, _] = preprocess(
                '../../FEM_result/Rectangular_400x200_2layers_RW_15HZ/ProbeData-' + str(10*i) + '.mat')
            flag = np.abs(y_star-150)<0.0000001
            x_star = (x_star[flag]-125)*1000
            v1_star = v1_star[flag]
            fig, ax = plt.subplots(figsize=(8, 5))
            # ax.set_aspect('equal')
            ax.scatter(x_star/1000, v1_star, marker='*', color='red', s=5, alpha=1.0, label=r'$\mathrm{Meas.\ (FEA)}$')
            # ax.scatter(x_pred, v1_pred, marker='^', alpha=0.4, color='red', s=7, label='PINN')
            ax.plot(x_pred/1000, v1_pred, '-', alpha=1, color='blue', label=r'$\mathrm{PINN}$')
            ax.set_xlim([-25, 25])
            ax.set_ylim([-3, 3])
            ax.set_xlabel(r'$x\ [m]$', fontsize=17)
            ax.set_ylabel(r'$v_1\ [m/s]$', fontsize=17)
            ax.tick_params(axis='y', labelsize=15, direction='in')
            ax.tick_params(axis='x', labelsize=15, direction='in')
            plt.legend(loc='lower right')
            plt.savefig('./waveheight/v1_' + str(i).zfill(3) + '.png', dpi=200)
            plt.close('all')
            # plt.show()

        ########### Plot the midline distribution ############
        shutil.rmtree('./midline_wave_height', ignore_errors=True)
        os.makedirs('./midline_wave_height')
        for i in range(0, N_t):
            cur_time = 0 + i * MAX_T / (N_t - 1)
            y_pred = np.linspace(-50000, 0, 201)
            y_pred = y_pred.flatten()[:, None]
            x_pred = y_pred*0
            t_pred = x_pred*0 + cur_time
            if cur_time <= 200:
                _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict1(x_pred, y_pred, t_pred)
            elif cur_time < 400:
                _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = model.predict2(x_pred, y_pred, t_pred)
            else:
                pass
            [x_star, y_star, _, _, _, v0_star, v1_star, va_star, s11_star, s22_star, s12_star, _] = preprocess(
                '../../FEM_result/Rectangular_400x200_2layers_RW_15HZ/ProbeData-' + str(10*i) + '.mat')
            flag = np.abs(x_star-125)<0.0000001
            y_star = (y_star[flag]-150)*1000
            v1_star = v1_star[flag]
            fig, ax = plt.subplots(figsize=(8, 5))
            # ax.set_aspect('equal')
            ax.scatter(-y_star/1000, v1_star, marker='*', color='red', s=5, alpha=1.0, label=r'$\mathrm{Meas.\ (FEA)}$')
            # ax.scatter(x_pred, v1_pred, marker='^', alpha=0.4, color='red', s=7, label='PINN')
            ax.plot(-y_pred/1000, v1_pred, alpha=1, color='blue', label=r'$\mathrm{PINN}$')
            ax.set_xlabel(r'$y\ [m]$', fontsize=17)
            ax.set_ylabel(r'$v_1\ [m/s]$', fontsize=17)
            ax.set_xlim([0, 50])
            ax.set_ylim([-2.5, 2.5])
            ax.tick_params(axis='y', labelsize=15, direction='in')
            ax.tick_params(axis='x', labelsize=15, direction='in')
            plt.legend(loc='lower right')
            plt.savefig('./midline_wave_height/v1_' + str(i).zfill(3) + '.png', dpi=200)
            plt.close('all')


    # Error propagation - Part 1: save data to array
    pred, truth = [], []
    for i in range(N_t):
        cur_time = 0 + i * MAX_T / (N_t - 1)
        [x_star, y_star, _, _, _, v0_star, v1_star, _, s11_star, s22_star, s12_star,_] = preprocess(
            '../../FEM_result/Rectangular_400x200_2layers_RW_15HZ/ProbeData-' + str(10 * i) + '.mat')
        x_star = (x_star - 125) * 1000  # [150, 250] to [-50,000, 50,000]
        y_star = (y_star - 150) * 1000
        t_star = np.zeros((x_star.size, 1))
        t_star.fill(cur_time)
        s11_star = s11_star / 1000000   # Pa to MPa
        s22_star = s22_star / 1000000
        s12_star = s12_star / 1000000
        #
        truth_i = np.concatenate([v0_star, v1_star, s11_star, s22_star, s12_star], axis=1)
        truth.append(truth_i)
        #
        if cur_time <= 200:
            predict_func= model.predict1
        elif cur_time <= 400:
            predict_func= model.predict2
        else:
            raise ValueError("Time range out of bound [0, 400]ms but is {}".format(cur_time))
        _, _, v0_pred, v1_pred, s11_pred, s22_pred, s12_pred = predict_func(x_star, y_star, t_star)
        pred_i = np.concatenate([v0_pred, v1_pred, s11_pred, s22_pred, s12_pred], axis=1)
        pred.append(pred_i)
    #
    pred_41x17010x5 = np.stack(pred)
    truth_41x17010x5 = np.stack(truth)
    #
    scipy.io.savemat('result_41x17010x5_[FEM,PINN].mat', {'x': x_star, 'y': y_star, 'PINN': pred_41x17010x5, 'FEM': truth_41x17010x5})

    # Error propagation - Part 2: plot the accumulative error
    data  = scipy.io.loadmat('./result_41x17010x5_[FEM,PINN].mat')
    vel_PINN = data['PINN'][:, :, :2]
    vel_FEM = data['FEM'][:, :, :2]
    sig_PINN = data['PINN'][:, :, 2:]
    sig_FEM = data['FEM'][:, :, 2:]

    # Square Error (SE) and accumulative Mean Square Error (MSE)
    vel_SE = np.mean((vel_PINN - vel_FEM) ** 2, axis=(1, 2))
    vel_accum_MSE = np.array([[i*0.01, np.sqrt(vel_SE[:i+1].mean())] for i in range(41)])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(vel_accum_MSE[:, 0], vel_accum_MSE[:, 1], alpha=0.8, linewidth=2, color='black')
    ax.set_xlim([0, 0.4])
    ax.set_ylim([0, 0.008])
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel(r'$t\ [s]$', fontsize=13)
    ax.set_ylabel(r'$MSE$', fontsize=13)
    ax.tick_params(labelsize=12, direction='in')
    plt.savefig('./vel_err_propa_two_layer.pdf')
    plt.savefig('./vel_err_propa_two_layer.png', dpi=200)
    plt.close()

    sig_SE = np.mean((sig_PINN - sig_FEM) ** 2, axis=(1, 2))
    sig_accum_MSE = np.array([[i*0.01, np.sqrt(sig_SE[:i+1].mean())] for i in range(41)])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sig_accum_MSE[:, 0], sig_accum_MSE[:, 1], alpha=0.8, linewidth=2, color='black')
    ax.set_xlim([0, 0.4])
    ax.set_ylim([0, 0.006])
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel(r'$t\ [s]$', fontsize=13)
    ax.set_ylabel(r'$MSE$', fontsize=13)
    ax.tick_params(labelsize=12, direction='in')
    plt.savefig('./sig_err_propa_two_layer.png', dpi=200)
    plt.savefig('./sig_err_propa_two_layer.pdf')
    plt.close()

    pass

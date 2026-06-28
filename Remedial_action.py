#!/usr/bin/env python

# import modules {{{
# system modules
import sys
import glob
import os
import platform
import copy
import shutil
import math
from scipy.stats import cauchy
import flopy.utils.binaryfile as bf
from tempfile import TemporaryDirectory

import flopyUtils
#import flopyUtils

if 'Linux' in platform.platform():
    sys.path.append('./code/flopy-utils')
else:
    sys.path.append("C:\\Users\\SUHHO LEE\\Desktop\\flopy\\code\\flopy-utils")
    sys.path.append("C:\\Users\\SUHHO LEE\\Desktop\\flopy")
# inwoo's packages
from organizer import *
from flopyUtils import *
import modules #load user defined function

import shapely
import numpy as np
import flopy, cmcrameri
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pareto
import geopandas
import random
# Gif making packages
import glob
from PIL import Image

# change EPSG
import osgeo
from osgeo import osr
import flopy.discretization.grid as fdg

# import csv file
import pandas

# parallel computing
import multiprocessing
import threading
# }}}
# Tools for GW-GA
import deap
from deap import creator
from deap import base
from deap import tools
import time
import adjustText
# }}}
# Performance metric
import hypervolume
import imageio
# }}}

figno = 1
steps = [8]
org = organizer(steps=steps)

# print(flopy.__version__)

def evalObjNSGA_7(mf, mt, i, workdir, welp_1, welp_2, welp_3,welp_4,welp_5,welp_6,welp_7,welp_8,welp_9,welp_10,welp_11,welp_12,queue, processlock):  # {{{
    # start processing
    processlock.acquire()

    workdir = './Remedial_action/'
    mf.name = 'mf'
    mf.model_ws = workdir+'/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)

    mt.name = 'mt'
    mt.model_ws = workdir+'/GA%d' % (i)
    if not os.path.isdir(mt._model_ws):
        os.mkdir(mt._model_ws)
    mt = ChangeOutputName(mt)
    #print('mt3d name = %s' % (mt.name))

    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # injection and pumping well
    wel_sp1 = [[0, 91, 53, -10], [0, 88, 45, -10]]
    wel_sp2 = [[0, 80, 25, -welp_1], [0, 87, 43, -welp_2], [0, 88, 45, -welp_3], [0, 89, 50, -welp_4], [0, 91, 53, -welp_5], [0, 92, 55, -welp_6], [0, 94, 57, -welp_7], [0, 42, 86, -welp_8], [0, 52, 89, -welp_9], [0, 61, 90, -welp_10], [0, 83, 88, -welp_11], [0, 122, 87, -welp_12]]
    wel_sp3 = [[0, 91, 53, 0], [0, 88, 45, 0]]
    stress_period_data = {0:wel_sp3, 53:wel_sp1, 59:wel_sp3, 84:wel_sp1, 88:wel_sp3, 96:wel_sp1, 99:wel_sp3, 403:wel_sp2}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # LMT Linkage with MT3DMS for multi-species mass transport modeling
    lmt = flopy.modflow.ModflowLmt(mf, output_file_name='mt3d_link.ftl')

    # set mt 3d variables.
    #ssm_data1 = []
    #itype = flopy.mt3d.Mt3dSsm.itype_dict()
    #pos = np.where(mf.bas6.ibound.array == 0)
    # print(np.shape(pos)[1])
    #for index in range(np.shape(pos)[1]):
        #ssm_data1.append([pos[0][i], pos[1][i], pos[2][i], 0, -1])

    # set pumping/injection well
    # for i in range(len(row)):
    # ssm_data1.append([0, welr, welc, 0, itype['WEL']])

    #stress_period_data = {0: ssm_data1}
    #ssm = flopy.mt3d.Mt3dSsm(mt, stress_period_data=stress_period_data, crch=0.0)

    # change ftl file name for flopy
    mt.ftlfilename = 'mt3d_link.ftl'

    # remove files, such as *.MAS and *.UCN
    if os.path.isdir(mt.model_ws):
        #if os.path.isfile(mt.model_ws + '/MT3D001.UCN'):
            #os.remove(mt.model_ws + '/MT3D001.UCN')
        if os.path.isfile(mt.model_ws + '/MT3D001.MAS'):
            os.remove(mt.model_ws + '/MT3D001.MAS')

    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)

    # run mt3d model
    mt.write_input()
    mt.run_model(silent=1)

    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = np.zeros((2,),dtype=float)
    cost1[0] = 1000000
    cost1[1] = 85.4 * (welp_1 + welp_2 + welp_3 + welp_4 + welp_5) * 720
    cost1 = np.sum(cost1)

    # get total concentration for second objective func.
    # use flopy package tool.
    #cobj_1 = flopy.utils.binaryfile.UcnFile(mt.model_ws + '/MT3D001.UCN')
    #c_1 = cobj_1.get_data(totim=cobj_1.get_times()[-1], mflay=1)
    mas_1 = mt.load_mas(mt.model_ws + '/MT3D001.MAS')
    mas_1 = np.array(mas_1.tolist())
    #print(np.shape(mas))
    #print(mas[:,6])
    cost2 = mas_1[:,6][-1]
    # output results
    queue.put([i, cost1, cost2])
    #done process
    processlock.release()
#}}}
def evalObjNSGA_2(mf, i, workdir, welp_1,welp_2,welp_3,welp_4,welp_5,welp_6,welp_7,welp_8,welp_9,welp_10,queue):  # {{{

    workdir = './Noseong/'
    mf.name = 'mf'
    mf.model_ws = workdir+'/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)


    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # injection and pumping well
    wel_sp1 = [[0, 235, 116, -welp_1], [0, 234, 72, -welp_2], [0, 239, 75, -welp_3], [0, 239, 113, -welp_4], [0, 243, 110, -welp_5], [0, 246, 77, -welp_6], [0, 256, 97, -welp_7], [0, 259, 73, -welp_8], [0, 273, 88, -welp_9], [0, 269, 68, -welp_10]]
    stress_period_data = {0:wel_sp1}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)


    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = (welp_1+welp_2+welp_3+welp_4+welp_5+welp_6+welp_7+welp_8+welp_9+welp_10-1000)**2

    hobj = flopy.utils.binaryfile.HeadFile(mf.model_ws + '/mf.hed')
    h_1 = hobj.get_data(totim=243.0, mflay=0)
    cost2 = h_1[233,96]+h_1[232,103]+h_1[247,84]+h_1[252,91]+h_1[270,76]+h_1[275,83]
    # output results
    queue.put([i, cost1, cost2])
#}}}
def evalObjNSGA_3(mf, mt, i, workdir, welr_1, welc_1, welr_2, welc_2, welr_3, welc_3, welr_4, welc_4, welr_5, welc_5, welr_6, welc_6, welr_7, welc_7, welr_8, welc_8, welr_9, welc_9, welr_10, welc_10, welp_1, welp_2, welp_3, welp_4, welp_5, welp_6, welp_7, welp_8, welp_9, welp_10,queue,processlock):
    # start processing
    processlock.acquire()

    workdir = './Remedial_action_6/'
    mf.name = 'mf'
    mf.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)

    mt.name = 'mt'
    mt.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mt._model_ws):
        os.mkdir(mt._model_ws)
    mt = ChangeOutputName(mt)
    # print('mt3d name = %s' % (mt.name))

    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # change well location
    wel_sp1 = [[0, welr_1, welc_1, -welp_1],[0, welr_2, welc_2, -welp_2],[0, welr_3, welc_3, -welp_3], [0, welr_4, welc_4, -welp_4], [0, welr_5, welc_5, -welp_5], [0, welr_6, welc_6, -welp_6],[0, welr_7, welc_7, -welp_7],[0, welr_8, welc_8, -welp_8], [0, welr_9, welc_9, -welp_9], [0, welr_10, welc_10, -welp_10]]
    wel_sp2 = [[0, welr_1, welc_1, 0],[0, welr_2, welc_2, 0],[0, welr_3, welc_3, 0], [0, welr_4, welc_4, 0], [0, welr_5, welc_5, 0], [0, welr_6, welc_6, 0],[0, welr_7, welc_7, 0],[0, welr_8, welc_8, 0], [0, welr_9, welc_9, 0], [0, welr_10, welc_10, 0]]
    stress_period_data = {0:wel_sp2, 36:wel_sp1, 72:wel_sp2}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # LMT Linkage with MT3DMS for multi-species mass transport modeling
    lmt = flopy.modflow.ModflowLmt(mf, output_file_name='mt3d_link.ftl')

    # change ftl file name for flopy
    mt.ftlfilename = 'mt3d_link.ftl'

    # remove files, such as *.MAS and *.UCN
    # MT3D001 is PCE and MT3D002 is TCE
    if os.path.isdir(mt.model_ws):
        if os.path.isfile(mt.model_ws + '/MT3D001.UCN'):
            os.remove(mt.model_ws + '/MT3D001.UCN')
        if os.path.isfile(mt.model_ws + '/MT3D001.MAS'):
            os.remove(mt.model_ws + '/MT3D001.MAS')
    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)

    # run mt3d model
    mt.write_input()
    mt.run_model(silent=1)

    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = np.zeros((2,),dtype=float)
    cost1[0] = 50000000
    cost1[1] = 85.4*(welp_1+welp_2+welp_3+welp_4+welp_5+welp_6+welp_7+welp_8+welp_9+welp_10)*1080
    cost1 = np.sum(cost1)

    # get total concentration for second objective func.
    # use flopy package tool.
    mas = mt.load_mas(mt.model_ws + '/MT3D001.MAS')
    mas = np.array(mas.tolist())
    cobj = flopy.utils.binaryfile.UcnFile(mt.model_ws + '/MT3D001.UCN')
    c = cobj.get_data(totim=cobj.get_times()[-1], mflay=0)
    #a = c[20,3]
    #print(a)
    #print(np.shape(mas))
    #print(mas[:,6])
    cost2 = abs(c[55,68] + c[43,88] + c[32,82] + c[65,29] + c[69,32] + c[80,36] + c[66,37] + c[64,35] + c[67,45])
    #print('cost1 = {}, cost2 = {}'.format(cost1,cost2))

    # output results
    queue.put([i, cost1, cost2])

    #Done process
    processlock.release()
#}}}
def evalObjNSGA_4(mf, mt, i, workdir, welr_1, welc_1, welr_2, welc_2, welp_1, welp_2, queue):
    workdir = './Remedial_action_5/'
    mf.name = 'mf'
    mf.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)

    mt.name = 'mt'
    mt.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mt._model_ws):
        os.mkdir(mt._model_ws)
    mt = ChangeOutputName(mt)
    # print('mt3d name = %s' % (mt.name))

    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # change well location
    wel_sp1 = [[0, welr_1, welc_1, -welp_1],[0, welr_2, welc_2, -welp_2]]
    wel_sp2 = [[0, welr_1, welc_1, 0],[0, welr_2, welc_2, 0]]
    stress_period_data = {0:wel_sp2, 29:wel_sp1, 34:wel_sp2, 38:wel_sp1, 39:wel_sp2, 43:wel_sp1, 45:wel_sp2}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # LMT Linkage with MT3DMS for multi-species mass transport modeling
    lmt = flopy.modflow.ModflowLmt(mf, output_file_name='mt3d_link.ftl')

    # change ftl file name for flopy
    mt.ftlfilename = 'mt3d_link.ftl'

    # remove files, such as *.MAS and *.UCN
    # MT3D001 is PCE and MT3D002 is TCE
    if os.path.isdir(mt.model_ws):
        if os.path.isfile(mt.model_ws + '/MT3D001.UCN'):
            os.remove(mt.model_ws + '/MT3D001.UCN')
        if os.path.isfile(mt.model_ws + '/MT3D001.MAS'):
            os.remove(mt.model_ws + '/MT3D001.MAS')
    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)

    # run mt3d model
    mt.write_input()
    mt.run_model(silent=1)

    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = np.zeros((2,),dtype=float)
    cost1[0] = 19000000
    cost1[1] = 85.4*(welp_1+welp_2)*180
    cost1 = np.sum(cost1)

    # get total concentration for second objective func.
    # use flopy package tool.
    mas = mt.load_mas(mt.model_ws + '/MT3D001.MAS')
    mas = np.array(mas.tolist())
    cobj = flopy.utils.binaryfile.UcnFile(mt.model_ws + '/MT3D001.UCN')
    c = cobj.get_data(totim=1410.0, mflay=0)
    #a = c[20,3]
    #print(a)
    #print(np.shape(mas))
    #print(mas[:,6])
    cost2 = c[65,29] + c[57,34]
    #print('cost1 = {}, cost2 = {}'.format(cost1,cost2))

    # output results
    queue.put([i, cost1, cost2])
#}}}
def evalObjNSGA_5(mf, mt, i, workdir, welr_1, welc_1, welr_2, welc_2, welr_3, welc_3, welr_4, welc_4, welr_5, welc_5, welr_6, welc_6, welr_7, welc_7, welr_8, welc_8, welr_9, welc_9, welr_10, welc_10, welp_1, welp_2, welp_3, welp_4, welp_5, welp_6, welp_7, welp_8, welp_9, welp_10,queue,processlock):
    #Start processing
    processlock.acquire()

    workdir = './Remedial_action_7/'
    mf.name = 'mf'
    mf.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)

    mt.name = 'mt'
    mt.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mt._model_ws):
        os.mkdir(mt._model_ws)
    mt = ChangeOutputName(mt)
    # print('mt3d name = %s' % (mt.name))

    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # change well location
    wel_sp1 = [[0, welr_1, welc_1, -welp_1],[0, welr_2, welc_2, -welp_2],[0, welr_3, welc_3, -welp_3], [0, welr_4, welc_4, -welp_4], [0, welr_5, welc_5, -welp_5], [0, welr_6, welc_6, -welp_6],[0, welr_7, welc_7, -welp_7],[0, welr_8, welc_8, -welp_8], [0, welr_9, welc_9, -welp_9], [0, welr_10, welc_10, -welp_10]]
    wel_sp2 = [[0, welr_1, welc_1, 0],[0, welr_2, welc_2, 0],[0, welr_3, welc_3, 0], [0, welr_4, welc_4, 0], [0, welr_5, welc_5, 0], [0, welr_6, welc_6, 0],[0, welr_7, welc_7, 0],[0, welr_8, welc_8, 0], [0, welr_9, welc_9, 0], [0, welr_10, welc_10, 0]]
    stress_period_data = {0:wel_sp2, 36:wel_sp1, 96:wel_sp2}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # LMT Linkage with MT3DMS for multi-species mass transport modeling
    lmt = flopy.modflow.ModflowLmt(mf, output_file_name='mt3d_link.ftl')

    # change ftl file name for flopy
    mt.ftlfilename = 'mt3d_link.ftl'

    # remove files, such as *.MAS and *.UCN
    # MT3D001 is PCE and MT3D002 is TCE
    if os.path.isdir(mt.model_ws):
        if os.path.isfile(mt.model_ws + '/MT3D001.UCN'):
            os.remove(mt.model_ws + '/MT3D001.UCN')
        if os.path.isfile(mt.model_ws + '/MT3D001.MAS'):
            os.remove(mt.model_ws + '/MT3D001.MAS')
    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)

    # run mt3d model
    mt.write_input()
    mt.run_model(silent=1)

    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = np.zeros((2,),dtype=float)
    cost1[0] = 50000000
    cost1[1] = 85.4*(welp_1+welp_2+welp_3+welp_4+welp_5+welp_6+welp_7+welp_8+welp_9+welp_10)*1800
    cost1 = np.sum(cost1)

    # get total concentration for second objective func.
    # use flopy package tool.
    mas = mt.load_mas(mt.model_ws + '/MT3D001.MAS')
    mas = np.array(mas.tolist())
    cobj = flopy.utils.binaryfile.UcnFile(mt.model_ws + '/MT3D001.UCN')
    c = cobj.get_data(totim=cobj.get_times()[-1], mflay=0)
    #a = c[20,3]
    #print(a)
    #print(np.shape(mas))
    #print(mas[:,6])
    cost2 = abs(c[55,68] + c[43,88] + c[32,82] + c[65,29] + c[69,32] + c[80,36] + c[66,37] + c[64,35] + c[67,45])
    #print('cost1 = {}, cost2 = {}'.format(cost1,cost2))

    # output results
    queue.put([i, cost1, cost2])
    # Done process
    processlock.release()
#}}}
def evalObjNSGA_6(mf, mt, i, workdir, welr_1, welc_1, welr_2, welc_2, welr_3, welc_3, welr_4, welc_4, welr_5, welc_5, welr_6, welc_6, welr_7, welc_7, welr_8, welc_8, welr_9, welc_9, welr_10, welc_10, welp_1, welp_2, welp_3, welp_4, welp_5, welp_6, welp_7, welp_8, welp_9, welp_10,queue,processlock):
    #Start process
    processlock.acquire()

    workdir = './Remedial_action_8/'
    mf.name = 'mf'
    mf.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)

    mt.name = 'mt'
    mt.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mt._model_ws):
        os.mkdir(mt._model_ws)
    mt = ChangeOutputName(mt)
    # print('mt3d name = %s' % (mt.name))

    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # change well location
    wel_sp1 = [[0, welr_1, welc_1, -welp_1],[0, welr_2, welc_2, -welp_2],[0, welr_3, welc_3, -welp_3], [0, welr_4, welc_4, -welp_4], [0, welr_5, welc_5, -welp_5], [0, welr_6, welc_6, -welp_6],[0, welr_7, welc_7, -welp_7],[0, welr_8, welc_8, -welp_8], [0, welr_9, welc_9, -welp_9], [0, welr_10, welc_10, -welp_10]]
    wel_sp2 = [[0, welr_1, welc_1, 0],[0, welr_2, welc_2, 0],[0, welr_3, welc_3, 0], [0, welr_4, welc_4, 0], [0, welr_5, welc_5, 0], [0, welr_6, welc_6, 0],[0, welr_7, welc_7, 0],[0, welr_8, welc_8, 0], [0, welr_9, welc_9, 0], [0, welr_10, welc_10, 0]]
    stress_period_data = {0:wel_sp2, 36:wel_sp1, 120:wel_sp2}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # LMT Linkage with MT3DMS for multi-species mass transport modeling
    lmt = flopy.modflow.ModflowLmt(mf, output_file_name='mt3d_link.ftl')

    # change ftl file name for flopy
    mt.ftlfilename = 'mt3d_link.ftl'

    # remove files, such as *.MAS and *.UCN
    # MT3D001 is PCE and MT3D002 is TCE
    if os.path.isdir(mt.model_ws):
        if os.path.isfile(mt.model_ws + '/MT3D001.UCN'):
            os.remove(mt.model_ws + '/MT3D001.UCN')
        if os.path.isfile(mt.model_ws + '/MT3D001.MAS'):
            os.remove(mt.model_ws + '/MT3D001.MAS')
    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)

    # run mt3d model
    mt.write_input()
    mt.run_model(silent=1)

    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = np.zeros((2,),dtype=float)
    cost1[0] = 50000000
    cost1[1] = 85.4*(welp_1+welp_2+welp_3+welp_4+welp_5+welp_6+welp_7+welp_8+welp_9+welp_10)*2520
    cost1 = np.sum(cost1)

    # get total concentration for second objective func.
    # use flopy package tool.
    mas = mt.load_mas(mt.model_ws + '/MT3D001.MAS')
    mas = np.array(mas.tolist())
    cobj = flopy.utils.binaryfile.UcnFile(mt.model_ws + '/MT3D001.UCN')
    c = cobj.get_data(totim=cobj.get_times()[-1], mflay=0)
    #a = c[20,3]
    #print(a)
    #print(np.shape(mas))
    #print(mas[:,6])
    cost2 = abs(c[55,68] + c[43,88] + c[32,82] + c[65,29] + c[69,32] + c[80,36] + c[66,37] + c[64,35] + c[67,45])
    #print('cost1 = {}, cost2 = {}'.format(cost1,cost2))

    # output results
    queue.put([i, cost1, cost2])

    #Done process
    processlock.release()
#}}}
def evalObjNSGA_8(mf, mt, i, workdir, welr_1, welc_1, welr_2, welc_2, welr_3, welc_3, welr_4, welc_4, welr_5, welc_5, welr_6, welc_6, welr_7, welc_7, welr_8, welc_8, welr_9, welc_9, welr_10, welc_10, welp_1, welp_2, welp_3, welp_4, welp_5, welp_6, welp_7, welp_8, welp_9, welp_10,queue,processlock):
    #Start process
    processlock.acquire()

    workdir = './Remedial_action_9/'
    mf.name = 'mf'
    mf.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)

    mt.name = 'mt'
    mt.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mt._model_ws):
        os.mkdir(mt._model_ws)
    mt = ChangeOutputName(mt)
    # print('mt3d name = %s' % (mt.name))

    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # change well location
    wel_sp1 = [[0, welr_1, welc_1, -welp_1],[0, welr_2, welc_2, -welp_2],[0, welr_3, welc_3, -welp_3], [0, welr_4, welc_4, -welp_4], [0, welr_5, welc_5, -welp_5], [0, welr_6, welc_6, -welp_6],[0, welr_7, welc_7, -welp_7],[0, welr_8, welc_8, -welp_8], [0, welr_9, welc_9, -welp_9], [0, welr_10, welc_10, -welp_10]]
    wel_sp2 = [[0, welr_1, welc_1, 0],[0, welr_2, welc_2, 0],[0, welr_3, welc_3, 0], [0, welr_4, welc_4, 0], [0, welr_5, welc_5, 0], [0, welr_6, welc_6, 0],[0, welr_7, welc_7, 0],[0, welr_8, welc_8, 0], [0, welr_9, welc_9, 0], [0, welr_10, welc_10, 0]]
    stress_period_data = {0:wel_sp2, 36:wel_sp1, 156:wel_sp2}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # LMT Linkage with MT3DMS for multi-species mass transport modeling
    lmt = flopy.modflow.ModflowLmt(mf, output_file_name='mt3d_link.ftl')

    # change ftl file name for flopy
    mt.ftlfilename = 'mt3d_link.ftl'

    # remove files, such as *.MAS and *.UCN
    # MT3D001 is PCE and MT3D002 is TCE
    if os.path.isdir(mt.model_ws):
        if os.path.isfile(mt.model_ws + '/MT3D001.UCN'):
            os.remove(mt.model_ws + '/MT3D001.UCN')
        if os.path.isfile(mt.model_ws + '/MT3D001.MAS'):
            os.remove(mt.model_ws + '/MT3D001.MAS')
    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)

    # run mt3d model
    mt.write_input()
    mt.run_model(silent=1)

    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = np.zeros((2,),dtype=float)
    cost1[0] = 50000000
    cost1[1] = 85.4*(welp_1+welp_2+welp_3+welp_4+welp_5+welp_6+welp_7+welp_8+welp_9+welp_10)*3600
    cost1 = np.sum(cost1)

    # get total concentration for second objective func.
    # use flopy package tool.
    mas = mt.load_mas(mt.model_ws + '/MT3D001.MAS')
    mas = np.array(mas.tolist())
    cobj = flopy.utils.binaryfile.UcnFile(mt.model_ws + '/MT3D001.UCN')
    c = cobj.get_data(totim=cobj.get_times()[-1], mflay=0)
    #a = c[20,3]
    #print(a)
    #print(np.shape(mas))
    #print(mas[:,6])
    cost2 = abs(c[55,68] + c[43,88] + c[32,82] + c[65,29] + c[69,32] + c[80,36] + c[66,37] + c[64,35] + c[67,45])
    #print('cost1 = {}, cost2 = {}'.format(cost1,cost2))

    # output results
    queue.put([i, cost1, cost2])

    #Done process
    processlock.release()
#}}}
def evalObjNSGA_9(mf, mt, i, workdir, welr_1, welc_1, welr_2, welc_2, welr_3, welc_3, welr_4, welc_4, welr_5, welc_5, welr_6, welc_6, welr_7, welc_7, welr_8, welc_8, welr_9, welc_9, welr_10, welc_10, welp_1, welp_2, welp_3, welp_4, welp_5, welp_6, welp_7, welp_8, welp_9, welp_10,queue,processlock):
    #Start process
    processlock.acquire()

    workdir = './Remedial_action_10/'
    mf.name = 'mf'
    mf.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)

    mt.name = 'mt'
    mt.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mt._model_ws):
        os.mkdir(mt._model_ws)
    mt = ChangeOutputName(mt)
    # print('mt3d name = %s' % (mt.name))

    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # change well location
    wel_sp1 = [[0, welr_1, welc_1, -welp_1],[0, welr_2, welc_2, -welp_2],[0, welr_3, welc_3, -welp_3], [0, welr_4, welc_4, -welp_4], [0, welr_5, welc_5, -welp_5], [0, welr_6, welc_6, -welp_6],[0, welr_7, welc_7, -welp_7],[0, welr_8, welc_8, -welp_8], [0, welr_9, welc_9, -welp_9], [0, welr_10, welc_10, -welp_10]]
    wel_sp2 = [[0, welr_1, welc_1, 0],[0, welr_2, welc_2, 0],[0, welr_3, welc_3, 0], [0, welr_4, welc_4, 0], [0, welr_5, welc_5, 0], [0, welr_6, welc_6, 0],[0, welr_7, welc_7, 0],[0, welr_8, welc_8, 0], [0, welr_9, welc_9, 0], [0, welr_10, welc_10, 0]]
    stress_period_data = {0:wel_sp2, 36:wel_sp1, 167:wel_sp2}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # LMT Linkage with MT3DMS for multi-species mass transport modeling
    lmt = flopy.modflow.ModflowLmt(mf, output_file_name='mt3d_link.ftl')

    # change ftl file name for flopy
    mt.ftlfilename = 'mt3d_link.ftl'

    # remove files, such as *.MAS and *.UCN
    # MT3D001 is PCE and MT3D002 is TCE
    if os.path.isdir(mt.model_ws):
        if os.path.isfile(mt.model_ws + '/MT3D001.UCN'):
            os.remove(mt.model_ws + '/MT3D001.UCN')
        if os.path.isfile(mt.model_ws + '/MT3D001.MAS'):
            os.remove(mt.model_ws + '/MT3D001.MAS')
    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)

    # run mt3d model
    mt.write_input()
    mt.run_model(silent=1)

    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = np.zeros((2,),dtype=float)
    cost1[0] = 50000000
    cost1[1] = 85.4*(welp_1+welp_2+welp_3+welp_4+welp_5+welp_6+welp_7+welp_8+welp_9+welp_10)*3960
    cost1 = np.sum(cost1)

    # get total concentration for second objective func.
    # use flopy package tool.
    mas = mt.load_mas(mt.model_ws + '/MT3D001.MAS')
    mas = np.array(mas.tolist())
    cobj = flopy.utils.binaryfile.UcnFile(mt.model_ws + '/MT3D001.UCN')
    c = cobj.get_data(totim=cobj.get_times()[-1], mflay=0)
    #a = c[20,3]
    #print(a)
    #print(np.shape(mas))
    #print(mas[:,6])
    cost2 = abs(c[55,68] + c[43,88] + c[32,82] + c[65,29] + c[69,32] + c[80,36] + c[66,37] + c[64,35] + c[67,45])
    #print('cost1 = {}, cost2 = {}'.format(cost1,cost2))

    # output results
    queue.put([i, cost1, cost2])

    #Done process
    processlock.release()
#}}}
def evalObjNSGA_8years(mf, mt, i, workdir, welr_1, welc_1, welr_2, welc_2, welr_3, welc_3, welr_4, welc_4, welr_5, welc_5, welr_6, welc_6, welr_7, welc_7, welr_8, welc_8, welr_9, welc_9, welr_10, welc_10, welp_1, welp_2, welp_3, welp_4, welp_5, welp_6, welp_7, welp_8, welp_9, welp_10,queue,processlock):
    #Start process
    processlock.acquire()

    workdir = './Remedial_action_11/'
    mf.name = 'mf'
    mf.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)

    mt.name = 'mt'
    mt.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mt._model_ws):
        os.mkdir(mt._model_ws)
    mt = ChangeOutputName(mt)
    # print('mt3d name = %s' % (mt.name))

    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # change well location
    wel_sp1 = [[0, welr_1, welc_1, -welp_1],[0, welr_2, welc_2, -welp_2],[0, welr_3, welc_3, -welp_3], [0, welr_4, welc_4, -welp_4], [0, welr_5, welc_5, -welp_5], [0, welr_6, welc_6, -welp_6],[0, welr_7, welc_7, -welp_7],[0, welr_8, welc_8, -welp_8], [0, welr_9, welc_9, -welp_9], [0, welr_10, welc_10, -welp_10]]
    wel_sp2 = [[0, welr_1, welc_1, 0],[0, welr_2, welc_2, 0],[0, welr_3, welc_3, 0], [0, welr_4, welc_4, 0], [0, welr_5, welc_5, 0], [0, welr_6, welc_6, 0],[0, welr_7, welc_7, 0],[0, welr_8, welc_8, 0], [0, welr_9, welc_9, 0], [0, welr_10, welc_10, 0]]
    stress_period_data = {0:wel_sp2, 36:wel_sp1, 132:wel_sp2}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # LMT Linkage with MT3DMS for multi-species mass transport modeling
    lmt = flopy.modflow.ModflowLmt(mf, output_file_name='mt3d_link.ftl')

    # change ftl file name for flopy
    mt.ftlfilename = 'mt3d_link.ftl'

    # remove files, such as *.MAS and *.UCN
    # MT3D001 is PCE and MT3D002 is TCE
    if os.path.isdir(mt.model_ws):
        if os.path.isfile(mt.model_ws + '/MT3D001.UCN'):
            os.remove(mt.model_ws + '/MT3D001.UCN')
        if os.path.isfile(mt.model_ws + '/MT3D001.MAS'):
            os.remove(mt.model_ws + '/MT3D001.MAS')
    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)

    # run mt3d model
    mt.write_input()
    mt.run_model(silent=1)

    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = np.zeros((2,),dtype=float)
    cost1[0] = 50000000
    cost1[1] = 85.4*(welp_1+welp_2+welp_3+welp_4+welp_5+welp_6+welp_7+welp_8+welp_9+welp_10)*2880
    cost1 = np.sum(cost1)

    # get total concentration for second objective func.
    # use flopy package tool.
    mas = mt.load_mas(mt.model_ws + '/MT3D001.MAS')
    mas = np.array(mas.tolist())
    cobj = flopy.utils.binaryfile.UcnFile(mt.model_ws + '/MT3D001.UCN')
    c = cobj.get_data(totim=cobj.get_times()[-1], mflay=0)
    #a = c[20,3]
    #print(a)
    #print(np.shape(mas))
    #print(mas[:,6])
    cost2 = abs(c[55,68] + c[43,88] + c[32,82] + c[65,29] + c[69,32] + c[80,36] + c[66,37] + c[64,35] + c[67,45])
    #print('cost1 = {}, cost2 = {}'.format(cost1,cost2))

    # output results
    queue.put([i, cost1, cost2])

    #Done process
    processlock.release()
#}}}
def evalObjNSGA_9years(mf, mt, i, workdir, welr_1, welc_1, welr_2, welc_2, welr_3, welc_3, welr_4, welc_4, welr_5, welc_5, welr_6, welc_6, welr_7, welc_7, welr_8, welc_8, welr_9, welc_9, welr_10, welc_10, welp_1, welp_2, welp_3, welp_4, welp_5, welp_6, welp_7, welp_8, welp_9, welp_10,queue,processlock):
    #Start process
    processlock.acquire()

    workdir = './Remedial_action_12/'
    mf.name = 'mf'
    mf.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mf._model_ws):
        os.mkdir(mf._model_ws)
    mf = ChangeOutputName(mf)

    mt.name = 'mt'
    mt.model_ws = workdir + '/GA%d' % (i)
    if not os.path.isdir(mt._model_ws):
        os.mkdir(mt._model_ws)
    mt = ChangeOutputName(mt)
    # print('mt3d name = %s' % (mt.name))

    # get pumping time.
    perlen = mf.dis.perlen.array[0]

    # change well location
    wel_sp1 = [[0, welr_1, welc_1, -welp_1],[0, welr_2, welc_2, -welp_2],[0, welr_3, welc_3, -welp_3], [0, welr_4, welc_4, -welp_4], [0, welr_5, welc_5, -welp_5], [0, welr_6, welc_6, -welp_6],[0, welr_7, welc_7, -welp_7],[0, welr_8, welc_8, -welp_8], [0, welr_9, welc_9, -welp_9], [0, welr_10, welc_10, -welp_10]]
    wel_sp2 = [[0, welr_1, welc_1, 0],[0, welr_2, welc_2, 0],[0, welr_3, welc_3, 0], [0, welr_4, welc_4, 0], [0, welr_5, welc_5, 0], [0, welr_6, welc_6, 0],[0, welr_7, welc_7, 0],[0, welr_8, welc_8, 0], [0, welr_9, welc_9, 0], [0, welr_10, welc_10, 0]]
    stress_period_data = {0:wel_sp2, 36:wel_sp1, 144:wel_sp2}
    flopy.modflow.ModflowWel(mf, stress_period_data=stress_period_data)

    # LMT Linkage with MT3DMS for multi-species mass transport modeling
    lmt = flopy.modflow.ModflowLmt(mf, output_file_name='mt3d_link.ftl')

    # change ftl file name for flopy
    mt.ftlfilename = 'mt3d_link.ftl'

    # remove files, such as *.MAS and *.UCN
    # MT3D001 is PCE and MT3D002 is TCE
    if os.path.isdir(mt.model_ws):
        if os.path.isfile(mt.model_ws + '/MT3D001.UCN'):
            os.remove(mt.model_ws + '/MT3D001.UCN')
        if os.path.isfile(mt.model_ws + '/MT3D001.MAS'):
            os.remove(mt.model_ws + '/MT3D001.MAS')
    # run modflow model
    mf.write_input()
    mf.run_model(silent=1)

    # run mt3d model
    mt.write_input()
    mt.run_model(silent=1)

    # cost function
    #  money for total pumping rate + remaining contaminant cost.
    #  m3/day * rho_water
    #print('%d th  total_mass = %f'%(i,total_mass))
    cost1 = np.zeros((2,),dtype=float)
    cost1[0] = 50000000
    cost1[1] = 85.4*(welp_1+welp_2+welp_3+welp_4+welp_5+welp_6+welp_7+welp_8+welp_9+welp_10)*3240
    cost1 = np.sum(cost1)

    # get total concentration for second objective func.
    # use flopy package tool.
    mas = mt.load_mas(mt.model_ws + '/MT3D001.MAS')
    mas = np.array(mas.tolist())
    cobj = flopy.utils.binaryfile.UcnFile(mt.model_ws + '/MT3D001.UCN')
    c = cobj.get_data(totim=cobj.get_times()[-1], mflay=0)
    #a = c[20,3]
    #print(a)
    #print(np.shape(mas))
    #print(mas[:,6])
    cost2 = abs(c[55,68] + c[43,88] + c[32,82] + c[65,29] + c[69,32] + c[80,36] + c[66,37] + c[64,35] + c[67,45])
    #print('cost1 = {}, cost2 = {}'.format(cost1,cost2))

    # output results
    queue.put([i, cost1, cost2])

    #Done process
    processlock.release()
#}}}
if perform(org, 'Optimization with NSGA-2 in Wonju site_3years'):# {{{
    namemf = 'mf'
    namemt3d = 'mt'
    mf_ws = './Remedial_action_3/mf_MODFLOW_text/'
    mt_ws = './Remedial_action_3/mt_MT3D'

    # set working directory
    workdir = './Remedial_action_6/'
    resultsdir = workdir + '/Results/'

    # set parameters
    debug = 0
    weight_conc = 10

    # depending on machine system, executio file should be changed.

    if sys.platform == 'linux': # linux system
        exe_name_mt3d='mt3d-usgs'
    else: # window system.
        exe_name_mt3d='mt3d-usgs_1.1.0_64.exe'

    # remove existed GA results {{{
    f= workdir # first make working dir
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Results/'
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Data/'
    if not os.path.isdir(f):
        os.mkdir(f)
    for f in glob.glob(workdir+'/GA*'):
        if os.path.isdir(f):
           shutil.rmtree(f)
    for f in glob.glob(workdir+'/Results/ga_gen*'):
        if os.path.isfile(f):
            os.remove(f)
    for f in glob.glob(workdir+'/Results/ga_results.txt'):
        if os.path.isfile(f):
            os.remove(f)
    # }}}

    # set GA parameters
    nper = 168
    perlen = [30 for i in range(168)]
    nstp = [1 for j in range(168)]
    steady = [False]

    # initialize multiprocessing with limited cpu
    processlock = multiprocessing.Semaphore(8)

    CXPB = 0.8  # probability of cross in genes.
    MUTPB = 0.1  # probability of mutation
    NGEN = 100   # number of generation for GA.
    npop = 60  # number of population of GA model.

    # check elapsed time
    time_start = time.time()

    # load all models.
    mf = flopy.modflow.Modflow.load('new_w_13yrs_new.mfn', version='mf2005', exe_name='mf2005', model_ws=mf_ws)
    mt = flopy.mt3d.Mt3dms.load('new_w_13yrs_new.nam', version='mt3d-usgs', exe_name=exe_name_mt3d, model_ws=mt_ws, modflowmodel=copy.deepcopy(mf))

    # update Dis for time domain.
    #mf.dis.nper = nper
    #mf.dis.perlen = perlen
    #mf.dis.nstp = nstp
    #mf.dis.steady = steady

    # Set origin of coordinate
    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16

    # Get xy grid
    xg, yg = flopyUtils.getXyGrid(mf, center=1)
    nrow = mf.dis.nrow
    ncol = mf.dis.ncol
    print('show xg shape = ', np.shape(xg))
    print('nrow = %d, ncol = %d' % (nrow, ncol))

    # contaminant area min max
    shpname = './Remedial_action_3/Data/Boundary_polys.shp'
    polygons = geopandas.read_file(shpname)
    # load well locations

    filename_1 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_2 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_3 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_4 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_5 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_6 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_7 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_8 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_9 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_10 = './Remedial_action_3/Data/Observation_well.xlsx'
    df_1 = pandas.read_excel(filename_1, sheet_name='Sheet1')
    df_2 = pandas.read_excel(filename_2, sheet_name='Sheet1')
    df_3 = pandas.read_excel(filename_3, sheet_name='Sheet1')
    df_4 = pandas.read_excel(filename_4, sheet_name='Sheet1')
    df_5 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_6 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_7 = pandas.read_excel(filename_7, sheet_name='Sheet1')
    df_8 = pandas.read_excel(filename_8, sheet_name='Sheet1')
    df_9 = pandas.read_excel(filename_9, sheet_name='Sheet1')
    df_10 = pandas.read_excel(filename_10, sheet_name='Sheet1')
    welx_1 = df_1['X']
    wely_1 = df_1['Y']
    welx_2 = df_2['X']
    wely_2 = df_2['Y']
    welx_3 = df_3['X']
    wely_3 = df_3['Y']
    welx_4 = df_4['X']
    wely_4 = df_4['Y']
    welx_5 = df_5['X']
    wely_5 = df_5['Y']
    welx_6 = df_6['X']
    wely_6 = df_6['Y']
    welx_7 = df_7['X']
    wely_7 = df_7['Y']
    welx_8 = df_8['X']
    wely_8 = df_8['Y']
    welx_9 = df_9['X']
    wely_9 = df_9['Y']
    welx_10 = df_10['X']
    wely_10 = df_10['Y']
    welz = np.zeros(np.shape(welx_1))
    well, welr_1, welc_1 = xyz2index(mf, welx_1, wely_1, welz)
    well, welr_2, welc_2 = xyz2index(mf, welx_2, wely_2, welz)
    well, welr_3, welc_3 = xyz2index(mf, welx_3, wely_3, welz)
    well, welr_4, welc_4 = xyz2index(mf, welx_4, wely_4, welz)
    well, welr_5, welc_5 = xyz2index(mf, welx_5, wely_5, welz)
    well, welr_6, welc_6 = xyz2index(mf, welx_6, wely_6, welz)
    well, welr_7, welc_7 = xyz2index(mf, welx_7, wely_7, welz)
    well, welr_8, welc_8 = xyz2index(mf, welx_8, wely_8, welz)
    well, welr_9, welc_9 = xyz2index(mf, welx_9, wely_9, welz)
    well, welr_10, welc_10 = xyz2index(mf, welx_10, wely_10, welz)

    # get well index
    #print('wel x,y shape = ', np.shape(welx_1))

    # DEAP individual Data type initialze {{{
    deap.creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
    deap.creator.create("Individual", np.ndarray, fitness=deap.creator.FitnessMin)

    # Creating toolbox to use DEAP toolbox
    toolbox = deap.base.Toolbox()

    # Attribute generator: define 'attr_bool' to be an attribute ('gene')
    #    attr_welr : row index of pumping well.
    #    attr_welc : column index of pumping well.
    #    attr_welp : pumping rate for "WEL" package.
    welp_low = 1
    welp_up = 100
    def randwelidx(nrow_low, nrow_up, ncol_low, ncol_up):
        r = random.randint(nrow_low,nrow_up)
        c = random.randint(ncol_low, ncol_up)
        return r,c
    #toolbox.register("attr_welindx", randwelidx, 0, nrow-1, 0, ncol-1)
    toolbox.register("attr_welindx_1", np.random.randint, 0, np.shape(welc_1)[0]-1)
    toolbox.register("attr_welindx_2", np.random.randint, 0, np.shape(welc_2)[0]-1)
    toolbox.register("attr_welindx_3", np.random.randint, 0, np.shape(welc_3)[0]-1)
    toolbox.register("attr_welindx_4", np.random.randint, 0, np.shape(welc_4)[0]-1)
    toolbox.register("attr_welindx_5", np.random.randint, 0, np.shape(welc_5)[0]-1)
    toolbox.register("attr_welindx_6", np.random.randint, 0, np.shape(welc_6)[0] - 1)
    toolbox.register("attr_welindx_7", np.random.randint, 0, np.shape(welc_7)[0] - 1)
    toolbox.register("attr_welindx_8", np.random.randint, 0, np.shape(welc_8)[0] - 1)
    toolbox.register("attr_welindx_9", np.random.randint, 0, np.shape(welc_9)[0] - 1)
    toolbox.register("attr_welindx_10", np.random.randint, 0, np.shape(welc_10)[0] - 1)
    toolbox.register("attr_welp_1", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_2", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_3", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_4", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_5", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_6", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_7", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_8", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_9", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_10", np.random.randint, welp_low, welp_up)
    # Structure initializers: define 'individual' to be an individual
    # Consisting of 50 'attr_bool' elements ('genes')
    toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual,(toolbox.attr_welindx_1, toolbox.attr_welindx_2, toolbox.attr_welindx_3, toolbox.attr_welindx_4, toolbox.attr_welindx_5, toolbox.attr_welindx_6, toolbox.attr_welindx_7, toolbox.attr_welindx_8, toolbox.attr_welindx_9, toolbox.attr_welindx_10, toolbox.attr_welp_1, toolbox.attr_welp_2, toolbox.attr_welp_3, toolbox.attr_welp_4, toolbox.attr_welp_5, toolbox.attr_welp_6, toolbox.attr_welp_7, toolbox.attr_welp_8, toolbox.attr_welp_9, toolbox.attr_welp_10), 1)


    # define the population to be a list of 'individual's
    toolbox.register("population", deap.tools.initRepeat, list, toolbox.individual)

    # ----------
    # Operator registration
    # ----------
    # register the goal / fitness function
    toolbox.register("evaluate", evalObjNSGA_3)

    def mutBenchmark(individual,low,up,std_welidx,indpb):
        # well location
        if random.random() < indpb:
            r,c = individual[0]
            r = r + int(random.gauss(0,std_welidx))
            c = c + int(random.gauss(0,std_welidx))
            if r < low[0][0]:
                r = low[0][0]
            elif r > up[0][1]:
                r = up[0][0]
            if c < low[0][0]:
                c = low[0][0]
            elif c > up[0][1]:
                c = up[0][1]
            individual[0] = (r,c)
        # update each pumping rate
        for i in range(1,len(individual)):
            if random.random() < indpb:
                individual[i] = random.uniform(low[i],up[i])

        return individual
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    # toolbox.register("mutate", tools.mutGaussian, indpb=0.20, mu=10, sigma=10)
    low = [0,0,0,0,0,0,0,0,0,0, welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low]
    up = [np.shape(welx_1)[0]-1,np.shape(welx_2)[0]-1,np.shape(welx_3)[0]-1,np.shape(welx_4)[0]-1,np.shape(welx_5)[0]-1,np.shape(welx_6)[0]-1,np.shape(welx_7)[0]-1,np.shape(welx_8)[0]-1,np.shape(welx_9)[0]-1,np.shape(welx_10)[0]-1,welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up]
    # register the crossover operator
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=low, up=up, eta=0)
    #low = [(0, 0), welp_1_low, welp_2_low, welp_3_low]
    #up  = [(nrow-1, ncol-1), welp_1_up, welp_2_up, welp_3_up]
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=0, indpb=0.1)

    # operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    # k  : number of selected individual
    # nd : non-dominated algorithm to use.
    toolbox.register("select", tools.selNSGA2, nd='standard')
    # }}}

    random.seed(0)

    # create an initial population of 50 individuals (where each individual is a list of integers)
    pop = toolbox.population(n=npop)

    print('check pop')

    print("Start of evolution")
    # Evaluate the entire population
    fitnesses1 = np.zeros((npop,))
    fitnesses2 = np.zeros((npop,))
    order = np.zeros((npop,))

    # multiprocessing
    queue = multiprocessing.Queue()
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    proc = []
    for i, ind in enumerate(invalid_ind):
        p = threading.Thread(target=toolbox.evaluate,
                    args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12], ind[13],ind[14],ind[15],ind[16],ind[17],ind[18], ind[19],queue,processlock,))
        proc.append(p)
        p.start()

    for i, p in enumerate(proc):
        p.join()
        order[i], fitnesses1[i], fitnesses2[i] = queue.get()

    # sort results. because the job results are unordered.
    fitnesses1 = fitnesses1[np.argsort(order)]
    fitnesses2 = fitnesses1[np.argsort(order)]

    # conduct main DEAP loop {{{
    for i in range(npop):
        pop[i].fitness.values = (fitnesses1[i],fitnesses2[i])

    # no actual selection
    pop = toolbox.select(pop, len(pop))
    #offspring = tools.selTournamentDCD(pop,int(npop/4)*4)
    #for ind in offspring:
    #    print(ind.fitness.crowding_dist)

    print("  Evaluated %i individuals" % len(pop))
    g = 0
    #with open(resultsdir + 'ga_gen%03d.txt' % (g), 'w') as fid:
    #    fid.write('index,welx,wely,welp_1,welp_2,welp_3,total_conc,cost1,cost2,cost3\n')
    #    for i in range(npop):
    #        fid.write('%d,%f,%f,%f,%f,%f,%f,%f,%f,%f\n' % (i, welx[pop[i][0]], wely[pop[i][0]], pop[i][1], pop[i][2], pop[i][3], fitnesses1[i], fitnesses2[i]))

    weli1_  = np.zeros((npop,))
    weli2_  = np.zeros((npop,))
    weli3_ = np.zeros((npop,))
    weli4_ = np.zeros((npop,))
    weli5_ = np.zeros((npop,))
    weli6_ = np.zeros((npop,))
    weli7_ = np.zeros((npop,))
    weli8_ = np.zeros((npop,))
    weli9_ = np.zeros((npop,))
    weli10_ = np.zeros((npop,))
    welx1_  = np.zeros((npop,))
    wely1_  = np.zeros((npop,))
    welx2_  = np.zeros((npop,))
    wely2_ = np.zeros((npop,))
    welx3_ = np.zeros((npop,))
    wely3_ = np.zeros((npop,))
    welx4_ = np.zeros((npop,))
    wely4_ = np.zeros((npop,))
    welx5_ = np.zeros((npop,))
    wely5_ = np.zeros((npop,))
    welx6_ = np.zeros((npop,))
    wely6_ = np.zeros((npop,))
    welx7_ = np.zeros((npop,))
    wely7_ = np.zeros((npop,))
    welx8_ = np.zeros((npop,))
    wely8_ = np.zeros((npop,))
    welx9_ = np.zeros((npop,))
    wely9_ = np.zeros((npop,))
    welx10_ = np.zeros((npop,))
    wely10_ = np.zeros((npop,))
    welp1_ = np.zeros((npop,))
    welp2_ = np.zeros((npop,))
    welp3_ = np.zeros((npop,))
    welp4_ = np.zeros((npop,))
    welp5_ = np.zeros((npop,))
    welp6_ = np.zeros((npop,))
    welp7_ = np.zeros((npop,))
    welp8_ = np.zeros((npop,))
    welp9_ = np.zeros((npop,))
    welp10_ = np.zeros((npop,))
    #print(np.shape(xg))

    for i, ind in enumerate(pop):
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
    data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_, welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_, welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data, columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4', 'wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7', 'welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10','welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5','welp_6', 'welp_7', 'welp_8', 'welp_9', 'welp_10','cost1(money)', 'cost2(conc)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))


    # Begin evolution
    for g in range(NGEN):  # {{{
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        #offspring = toolbox.select(pop, len(pop))
        offspring = modules.selTournamentDCD_(pop)
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover and mutation on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):

            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)

            toolbox.mutate(child1)
            toolbox.mutate(child2)
            del child1.fitness.values, child2.fitness.values
                # fitness values of the children must be recalculated later
                # del child1.fitness.values
                # del child2.fitness.values

        # for mutant in offspring:
            # mutate an individual with probability MUTPB
            # toolbox.mutate(mutant)
            # del mutant.fitness.values

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        proc = []
        for i, ind in enumerate(invalid_ind):
            #print('ind[0], ind[1], ind[2], ind[3] = %d, %f, %f, %f'%(ind[0], ind[1], ind[2], ind[3]))
            #print('welc = %d, welr = %d, welp_1 = %f, welp_2 = %f, welp_3 = %f'%(welc[ind[0]], welr[ind[0]], ind[1], ind[2], ind[3]))
            p = threading.Thread(target=toolbox.evaluate,
                        args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12],ind[13],ind[14],ind[15],ind[16],ind[17],ind[18],ind[19],queue,processlock,))
            proc.append(p)
            p.start()

        for i, p in enumerate(proc):
            order[i], fitnesses1[i], fitnesses2[i] = queue.get()

        fitnesses1 = fitnesses1[np.argsort(order)]
        fitnesses2 = fitnesses2[np.argsort(order)]

        print('update offspring fitnessses values')
        for ind, fit1, fit2 in zip(offspring, fitnesses1, fitnesses2):
            ind.fitness.values = (fit1,fit2)

        print("Evaluated %i individuals" % len(invalid_ind))
        # The population is selected by NSGA-2
        pop = toolbox.select(pop+offspring, npop)
        print('   save results.')
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = \
        welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], \
        wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
        data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_,
         welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_,
         welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
        df = pandas.DataFrame(data=data,columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4','wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7','welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10', 'welp_1','welp_2', 'welp_3', 'welp_4', 'welp_5', 'welp_6', 'welp_7', 'welp_8','welp_9', 'welp_10', 'cost1(money)', 'cost2(conc)'])
        df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g+1))
        # }}}

    print("-- End of (successful) evolution --")

    # show elapsed time.
    time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
#}}}
if perform(org, 'Optimization with NSGA-2 in Wonju site_5years'):# {{{
    namemf = 'mf'
    namemt3d = 'mt'
    mf_ws = './Remedial_action_3/mf_MODFLOW_text/'
    mt_ws = './Remedial_action_3/mt_MT3D'

    # set working directory
    workdir = './Remedial_action_7/'
    resultsdir = workdir + '/Results/'

    # set parameters
    debug = 0
    weight_conc = 10

    # depending on machine system, executio file should be changed.

    if sys.platform == 'linux': # linux system
        exe_name_mt3d='mt3d-usgs'
    else: # window system.
        exe_name_mt3d='mt3d-usgs_1.1.0_64.exe'

    # remove existed GA results {{{
    f= workdir # first make working dir
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Results/'
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Data/'
    if not os.path.isdir(f):
        os.mkdir(f)
    for f in glob.glob(workdir+'/GA*'):
        if os.path.isdir(f):
           shutil.rmtree(f)
    for f in glob.glob(workdir+'/Results/ga_gen*'):
        if os.path.isfile(f):
            os.remove(f)
    for f in glob.glob(workdir+'/Results/ga_results.txt'):
        if os.path.isfile(f):
            os.remove(f)
    # }}}

    # set GA parameters
    nper = 168
    perlen = [30 for i in range(168)]
    nstp = [1 for j in range(168)]
    steady = [False]

    # initialize multiprocessing with limited cpu
    processlock = multiprocessing.Semaphore(8)

    CXPB = 0.8  # probability of cross in genes.
    MUTPB = 0.1  # probability of mutation
    NGEN = 100   # number of generation for GA.
    npop = 60  # number of population of GA model.

    # check elapsed time
    time_start = time.time()

    # load all models.
    mf = flopy.modflow.Modflow.load('new_w_13yrs_new.mfn', version='mf2005', exe_name='mf2005', model_ws=mf_ws)
    mt = flopy.mt3d.Mt3dms.load('new_w_13yrs_new.nam', version='mt3d-usgs', exe_name=exe_name_mt3d, model_ws=mt_ws, modflowmodel=copy.deepcopy(mf))

    # update Dis for time domain.
    #mf.dis.nper = nper
    #mf.dis.perlen = perlen
    #mf.dis.nstp = nstp
    #mf.dis.steady = steady

    # Set origin of coordinate
    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16

    # Get xy grid
    xg, yg = flopyUtils.getXyGrid(mf, center=1)
    nrow = mf.dis.nrow
    ncol = mf.dis.ncol
    print('show xg shape = ', np.shape(xg))
    print('nrow = %d, ncol = %d' % (nrow, ncol))

    # contaminant area min max
    shpname = './Remedial_action_3/Data/Boundary_polys.shp'
    polygons = geopandas.read_file(shpname)
    # load well locations

    filename_1 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_2 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_3 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_4 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_5 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_6 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_7 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_8 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_9 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_10 = './Remedial_action_3/Data/Observation_well.xlsx'
    df_1 = pandas.read_excel(filename_1, sheet_name='Sheet1')
    df_2 = pandas.read_excel(filename_2, sheet_name='Sheet1')
    df_3 = pandas.read_excel(filename_3, sheet_name='Sheet1')
    df_4 = pandas.read_excel(filename_4, sheet_name='Sheet1')
    df_5 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_6 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_7 = pandas.read_excel(filename_7, sheet_name='Sheet1')
    df_8 = pandas.read_excel(filename_8, sheet_name='Sheet1')
    df_9 = pandas.read_excel(filename_9, sheet_name='Sheet1')
    df_10 = pandas.read_excel(filename_10, sheet_name='Sheet1')
    welx_1 = df_1['X']
    wely_1 = df_1['Y']
    welx_2 = df_2['X']
    wely_2 = df_2['Y']
    welx_3 = df_3['X']
    wely_3 = df_3['Y']
    welx_4 = df_4['X']
    wely_4 = df_4['Y']
    welx_5 = df_5['X']
    wely_5 = df_5['Y']
    welx_6 = df_6['X']
    wely_6 = df_6['Y']
    welx_7 = df_7['X']
    wely_7 = df_7['Y']
    welx_8 = df_8['X']
    wely_8 = df_8['Y']
    welx_9 = df_9['X']
    wely_9 = df_9['Y']
    welx_10 = df_10['X']
    wely_10 = df_10['Y']
    welz = np.zeros(np.shape(welx_1))
    well, welr_1, welc_1 = xyz2index(mf, welx_1, wely_1, welz)
    well, welr_2, welc_2 = xyz2index(mf, welx_2, wely_2, welz)
    well, welr_3, welc_3 = xyz2index(mf, welx_3, wely_3, welz)
    well, welr_4, welc_4 = xyz2index(mf, welx_4, wely_4, welz)
    well, welr_5, welc_5 = xyz2index(mf, welx_5, wely_5, welz)
    well, welr_6, welc_6 = xyz2index(mf, welx_6, wely_6, welz)
    well, welr_7, welc_7 = xyz2index(mf, welx_7, wely_7, welz)
    well, welr_8, welc_8 = xyz2index(mf, welx_8, wely_8, welz)
    well, welr_9, welc_9 = xyz2index(mf, welx_9, wely_9, welz)
    well, welr_10, welc_10 = xyz2index(mf, welx_10, wely_10, welz)

    # get well index
    #print('wel x,y shape = ', np.shape(welx_1))

    # DEAP individual Data type initialze {{{
    deap.creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
    deap.creator.create("Individual", np.ndarray, fitness=deap.creator.FitnessMin)

    # Creating toolbox to use DEAP toolbox
    toolbox = deap.base.Toolbox()

    # Attribute generator: define 'attr_bool' to be an attribute ('gene')
    #    attr_welr : row index of pumping well.
    #    attr_welc : column index of pumping well.
    #    attr_welp : pumping rate for "WEL" package.
    welp_low = 1
    welp_up = 100
    def randwelidx(nrow_low, nrow_up, ncol_low, ncol_up):
        r = random.randint(nrow_low,nrow_up)
        c = random.randint(ncol_low, ncol_up)
        return r,c
    #toolbox.register("attr_welindx", randwelidx, 0, nrow-1, 0, ncol-1)
    toolbox.register("attr_welindx_1", np.random.randint, 0, np.shape(welc_1)[0]-1)
    toolbox.register("attr_welindx_2", np.random.randint, 0, np.shape(welc_2)[0]-1)
    toolbox.register("attr_welindx_3", np.random.randint, 0, np.shape(welc_3)[0]-1)
    toolbox.register("attr_welindx_4", np.random.randint, 0, np.shape(welc_4)[0]-1)
    toolbox.register("attr_welindx_5", np.random.randint, 0, np.shape(welc_5)[0]-1)
    toolbox.register("attr_welindx_6", np.random.randint, 0, np.shape(welc_6)[0] - 1)
    toolbox.register("attr_welindx_7", np.random.randint, 0, np.shape(welc_7)[0] - 1)
    toolbox.register("attr_welindx_8", np.random.randint, 0, np.shape(welc_8)[0] - 1)
    toolbox.register("attr_welindx_9", np.random.randint, 0, np.shape(welc_9)[0] - 1)
    toolbox.register("attr_welindx_10", np.random.randint, 0, np.shape(welc_10)[0] - 1)
    toolbox.register("attr_welp_1", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_2", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_3", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_4", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_5", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_6", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_7", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_8", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_9", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_10", np.random.randint, welp_low, welp_up)
    # Structure initializers: define 'individual' to be an individual
    # Consisting of 50 'attr_bool' elements ('genes')
    toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual,(toolbox.attr_welindx_1, toolbox.attr_welindx_2, toolbox.attr_welindx_3, toolbox.attr_welindx_4, toolbox.attr_welindx_5, toolbox.attr_welindx_6, toolbox.attr_welindx_7, toolbox.attr_welindx_8, toolbox.attr_welindx_9, toolbox.attr_welindx_10, toolbox.attr_welp_1, toolbox.attr_welp_2, toolbox.attr_welp_3, toolbox.attr_welp_4, toolbox.attr_welp_5, toolbox.attr_welp_6, toolbox.attr_welp_7, toolbox.attr_welp_8, toolbox.attr_welp_9, toolbox.attr_welp_10), 1)


    # define the population to be a list of 'individual's
    toolbox.register("population", deap.tools.initRepeat, list, toolbox.individual)

    # ----------
    # Operator registration
    # ----------
    # register the goal / fitness function
    toolbox.register("evaluate", evalObjNSGA_5)

    def mutBenchmark(individual,low,up,std_welidx,indpb):
        # well location
        if random.random() < indpb:
            r,c = individual[0]
            r = r + int(random.gauss(0,std_welidx))
            c = c + int(random.gauss(0,std_welidx))
            if r < low[0][0]:
                r = low[0][0]
            elif r > up[0][1]:
                r = up[0][0]
            if c < low[0][0]:
                c = low[0][0]
            elif c > up[0][1]:
                c = up[0][1]
            individual[0] = (r,c)
        # update each pumping rate
        for i in range(1,len(individual)):
            if random.random() < indpb:
                individual[i] = random.uniform(low[i],up[i])

        return individual
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    # toolbox.register("mutate", tools.mutGaussian, indpb=0.20, mu=10, sigma=10)
    low = [0,0,0,0,0,0,0,0,0,0, welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low]
    up = [np.shape(welx_1)[0]-1,np.shape(welx_2)[0]-1,np.shape(welx_3)[0]-1,np.shape(welx_4)[0]-1,np.shape(welx_5)[0]-1,np.shape(welx_6)[0]-1,np.shape(welx_7)[0]-1,np.shape(welx_8)[0]-1,np.shape(welx_9)[0]-1,np.shape(welx_10)[0]-1,welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up]
    # register the crossover operator
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=low, up=up, eta=0)
    #low = [(0, 0), welp_1_low, welp_2_low, welp_3_low]
    #up  = [(nrow-1, ncol-1), welp_1_up, welp_2_up, welp_3_up]
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=0, indpb=0.1)

    # operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    # k  : number of selected individual
    # nd : non-dominated algorithm to use.
    toolbox.register("select", tools.selNSGA2, nd='standard')
    # }}}

    random.seed(0)

    # create an initial population of 50 individuals (where each individual is a list of integers)
    pop = toolbox.population(n=npop)

    print('check pop')

    print("Start of evolution")
    # Evaluate the entire population
    fitnesses1 = np.zeros((npop,))
    fitnesses2 = np.zeros((npop,))
    order = np.zeros((npop,))

    # multiprocessing
    queue = multiprocessing.Queue()
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    proc = []
    for i, ind in enumerate(invalid_ind):
        p = threading.Thread(target=toolbox.evaluate,
                    args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12], ind[13],ind[14],ind[15],ind[16],ind[17],ind[18], ind[19],queue,processlock,))
        proc.append(p)
        p.start()

    for i, p in enumerate(proc):
        p.join()
        order[i], fitnesses1[i], fitnesses2[i] = queue.get()

    # sort results. because the job results are unordered.
    fitnesses1 = fitnesses1[np.argsort(order)]
    fitnesses2 = fitnesses1[np.argsort(order)]

    # conduct main DEAP loop {{{
    for i in range(npop):
        pop[i].fitness.values = (fitnesses1[i],fitnesses2[i])

    # no actual selection
    pop = toolbox.select(pop, len(pop))
    #offspring = tools.selTournamentDCD(pop,int(npop/4)*4)
    #for ind in offspring:
    #    print(ind.fitness.crowding_dist)

    print("  Evaluated %i individuals" % len(pop))
    g = 0
    #with open(resultsdir + 'ga_gen%03d.txt' % (g), 'w') as fid:
    #    fid.write('index,welx,wely,welp_1,welp_2,welp_3,total_conc,cost1,cost2,cost3\n')
    #    for i in range(npop):
    #        fid.write('%d,%f,%f,%f,%f,%f,%f,%f,%f,%f\n' % (i, welx[pop[i][0]], wely[pop[i][0]], pop[i][1], pop[i][2], pop[i][3], fitnesses1[i], fitnesses2[i]))

    weli1_  = np.zeros((npop,))
    weli2_  = np.zeros((npop,))
    weli3_ = np.zeros((npop,))
    weli4_ = np.zeros((npop,))
    weli5_ = np.zeros((npop,))
    weli6_ = np.zeros((npop,))
    weli7_ = np.zeros((npop,))
    weli8_ = np.zeros((npop,))
    weli9_ = np.zeros((npop,))
    weli10_ = np.zeros((npop,))
    welx1_  = np.zeros((npop,))
    wely1_  = np.zeros((npop,))
    welx2_  = np.zeros((npop,))
    wely2_ = np.zeros((npop,))
    welx3_ = np.zeros((npop,))
    wely3_ = np.zeros((npop,))
    welx4_ = np.zeros((npop,))
    wely4_ = np.zeros((npop,))
    welx5_ = np.zeros((npop,))
    wely5_ = np.zeros((npop,))
    welx6_ = np.zeros((npop,))
    wely6_ = np.zeros((npop,))
    welx7_ = np.zeros((npop,))
    wely7_ = np.zeros((npop,))
    welx8_ = np.zeros((npop,))
    wely8_ = np.zeros((npop,))
    welx9_ = np.zeros((npop,))
    wely9_ = np.zeros((npop,))
    welx10_ = np.zeros((npop,))
    wely10_ = np.zeros((npop,))
    welp1_ = np.zeros((npop,))
    welp2_ = np.zeros((npop,))
    welp3_ = np.zeros((npop,))
    welp4_ = np.zeros((npop,))
    welp5_ = np.zeros((npop,))
    welp6_ = np.zeros((npop,))
    welp7_ = np.zeros((npop,))
    welp8_ = np.zeros((npop,))
    welp9_ = np.zeros((npop,))
    welp10_ = np.zeros((npop,))
    #print(np.shape(xg))

    for i, ind in enumerate(pop):
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
    data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_, welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_, welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data, columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4', 'wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7', 'welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10','welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5','welp_6', 'welp_7', 'welp_8', 'welp_9', 'welp_10','cost1(money)', 'cost2(conc)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))


    # Begin evolution
    for g in range(NGEN):  # {{{
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        #offspring = toolbox.select(pop, len(pop))
        offspring = modules.selTournamentDCD_(pop)
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover and mutation on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):

            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)

            toolbox.mutate(child1)
            toolbox.mutate(child2)
            del child1.fitness.values, child2.fitness.values
                # fitness values of the children must be recalculated later
                # del child1.fitness.values
                # del child2.fitness.values

        # for mutant in offspring:
            # mutate an individual with probability MUTPB
            # toolbox.mutate(mutant)
            # del mutant.fitness.values

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        proc = []
        for i, ind in enumerate(invalid_ind):
            #print('ind[0], ind[1], ind[2], ind[3] = %d, %f, %f, %f'%(ind[0], ind[1], ind[2], ind[3]))
            #print('welc = %d, welr = %d, welp_1 = %f, welp_2 = %f, welp_3 = %f'%(welc[ind[0]], welr[ind[0]], ind[1], ind[2], ind[3]))
            p = threading.Thread(target=toolbox.evaluate,
                        args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12],ind[13],ind[14],ind[15],ind[16],ind[17],ind[18],ind[19],queue,processlock,))
            proc.append(p)
            p.start()

        for i, p in enumerate(proc):
            order[i], fitnesses1[i], fitnesses2[i] = queue.get()

        fitnesses1 = fitnesses1[np.argsort(order)]
        fitnesses2 = fitnesses2[np.argsort(order)]

        print('update offspring fitnessses values')
        for ind, fit1, fit2 in zip(offspring, fitnesses1, fitnesses2):
            ind.fitness.values = (fit1,fit2)

        print("Evaluated %i individuals" % len(invalid_ind))
        # The population is selected by NSGA-2
        pop = toolbox.select(pop+offspring, npop)
        print('   save results.')
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = \
        welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], \
        wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
        data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_,
         welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_,
         welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
        df = pandas.DataFrame(data=data,columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4','wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7','welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10', 'welp_1','welp_2', 'welp_3', 'welp_4', 'welp_5', 'welp_6', 'welp_7', 'welp_8','welp_9', 'welp_10', 'cost1(money)', 'cost2(conc)'])
        df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g+1))
        # }}}

    print("-- End of (successful) evolution --")

    # show elapsed time.
    time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
#}}}
if perform(org, 'Optimization with NSGA-2 in Wonju site_7years'):# {{{
    namemf = 'mf'
    namemt3d = 'mt'
    mf_ws = './Remedial_action_3/mf_MODFLOW_text/'
    mt_ws = './Remedial_action_3/mt_MT3D'

    # set working directory
    workdir = './Remedial_action_8/'
    resultsdir = workdir + '/Results/'

    # set parameters
    debug = 0
    weight_conc = 10

    # depending on machine system, executio file should be changed.

    if sys.platform == 'linux': # linux system
        exe_name_mt3d='mt3d-usgs'
    else: # window system.
        exe_name_mt3d='mt3d-usgs_1.1.0_64.exe'

    # remove existed GA results {{{
    f= workdir # first make working dir
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Results/'
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Data/'
    if not os.path.isdir(f):
        os.mkdir(f)
    for f in glob.glob(workdir+'/GA*'):
        if os.path.isdir(f):
           shutil.rmtree(f)
    for f in glob.glob(workdir+'/Results/ga_gen*'):
        if os.path.isfile(f):
            os.remove(f)
    for f in glob.glob(workdir+'/Results/ga_results.txt'):
        if os.path.isfile(f):
            os.remove(f)
    # }}}

    # set GA parameters
    nper = 168
    perlen = [30 for i in range(168)]
    nstp = [1 for j in range(168)]
    steady = [False]

    # initialize multiprocessing with limited cpu
    processlock = multiprocessing.Semaphore(8)

    CXPB = 0.8  # probability of cross in genes.
    MUTPB = 0.1  # probability of mutation
    NGEN = 100   # number of generation for GA.
    npop = 60  # number of population of GA model.

    # check elapsed time
    time_start = time.time()

    # load all models.
    mf = flopy.modflow.Modflow.load('new_w_13yrs_new.mfn', version='mf2005', exe_name='mf2005', model_ws=mf_ws)
    mt = flopy.mt3d.Mt3dms.load('new_w_13yrs_new.nam', version='mt3d-usgs', exe_name=exe_name_mt3d, model_ws=mt_ws, modflowmodel=copy.deepcopy(mf))

    # update Dis for time domain.
    #mf.dis.nper = nper
    #mf.dis.perlen = perlen
    #mf.dis.nstp = nstp
    #mf.dis.steady = steady

    # Set origin of coordinate
    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16

    # Get xy grid
    xg, yg = flopyUtils.getXyGrid(mf, center=1)
    nrow = mf.dis.nrow
    ncol = mf.dis.ncol
    print('show xg shape = ', np.shape(xg))
    print('nrow = %d, ncol = %d' % (nrow, ncol))

    # contaminant area min max
    shpname = './Remedial_action_3/Data/Boundary_polys.shp'
    polygons = geopandas.read_file(shpname)
    # load well locations

    filename_1 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_2 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_3 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_4 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_5 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_6 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_7 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_8 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_9 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_10 = './Remedial_action_3/Data/Observation_well.xlsx'
    df_1 = pandas.read_excel(filename_1, sheet_name='Sheet1')
    df_2 = pandas.read_excel(filename_2, sheet_name='Sheet1')
    df_3 = pandas.read_excel(filename_3, sheet_name='Sheet1')
    df_4 = pandas.read_excel(filename_4, sheet_name='Sheet1')
    df_5 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_6 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_7 = pandas.read_excel(filename_7, sheet_name='Sheet1')
    df_8 = pandas.read_excel(filename_8, sheet_name='Sheet1')
    df_9 = pandas.read_excel(filename_9, sheet_name='Sheet1')
    df_10 = pandas.read_excel(filename_10, sheet_name='Sheet1')
    welx_1 = df_1['X']
    wely_1 = df_1['Y']
    welx_2 = df_2['X']
    wely_2 = df_2['Y']
    welx_3 = df_3['X']
    wely_3 = df_3['Y']
    welx_4 = df_4['X']
    wely_4 = df_4['Y']
    welx_5 = df_5['X']
    wely_5 = df_5['Y']
    welx_6 = df_6['X']
    wely_6 = df_6['Y']
    welx_7 = df_7['X']
    wely_7 = df_7['Y']
    welx_8 = df_8['X']
    wely_8 = df_8['Y']
    welx_9 = df_9['X']
    wely_9 = df_9['Y']
    welx_10 = df_10['X']
    wely_10 = df_10['Y']
    welz = np.zeros(np.shape(welx_1))
    well, welr_1, welc_1 = xyz2index(mf, welx_1, wely_1, welz)
    well, welr_2, welc_2 = xyz2index(mf, welx_2, wely_2, welz)
    well, welr_3, welc_3 = xyz2index(mf, welx_3, wely_3, welz)
    well, welr_4, welc_4 = xyz2index(mf, welx_4, wely_4, welz)
    well, welr_5, welc_5 = xyz2index(mf, welx_5, wely_5, welz)
    well, welr_6, welc_6 = xyz2index(mf, welx_6, wely_6, welz)
    well, welr_7, welc_7 = xyz2index(mf, welx_7, wely_7, welz)
    well, welr_8, welc_8 = xyz2index(mf, welx_8, wely_8, welz)
    well, welr_9, welc_9 = xyz2index(mf, welx_9, wely_9, welz)
    well, welr_10, welc_10 = xyz2index(mf, welx_10, wely_10, welz)

    # get well index
    #print('wel x,y shape = ', np.shape(welx_1))

    # DEAP individual Data type initialze {{{
    deap.creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
    deap.creator.create("Individual", np.ndarray, fitness=deap.creator.FitnessMin)

    # Creating toolbox to use DEAP toolbox
    toolbox = deap.base.Toolbox()

    # Attribute generator: define 'attr_bool' to be an attribute ('gene')
    #    attr_welr : row index of pumping well.
    #    attr_welc : column index of pumping well.
    #    attr_welp : pumping rate for "WEL" package.
    welp_low = 1
    welp_up = 100
    def randwelidx(nrow_low, nrow_up, ncol_low, ncol_up):
        r = random.randint(nrow_low,nrow_up)
        c = random.randint(ncol_low, ncol_up)
        return r,c
    #toolbox.register("attr_welindx", randwelidx, 0, nrow-1, 0, ncol-1)
    toolbox.register("attr_welindx_1", np.random.randint, 0, np.shape(welc_1)[0]-1)
    toolbox.register("attr_welindx_2", np.random.randint, 0, np.shape(welc_2)[0]-1)
    toolbox.register("attr_welindx_3", np.random.randint, 0, np.shape(welc_3)[0]-1)
    toolbox.register("attr_welindx_4", np.random.randint, 0, np.shape(welc_4)[0]-1)
    toolbox.register("attr_welindx_5", np.random.randint, 0, np.shape(welc_5)[0]-1)
    toolbox.register("attr_welindx_6", np.random.randint, 0, np.shape(welc_6)[0] - 1)
    toolbox.register("attr_welindx_7", np.random.randint, 0, np.shape(welc_7)[0] - 1)
    toolbox.register("attr_welindx_8", np.random.randint, 0, np.shape(welc_8)[0] - 1)
    toolbox.register("attr_welindx_9", np.random.randint, 0, np.shape(welc_9)[0] - 1)
    toolbox.register("attr_welindx_10", np.random.randint, 0, np.shape(welc_10)[0] - 1)
    toolbox.register("attr_welp_1", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_2", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_3", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_4", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_5", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_6", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_7", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_8", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_9", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_10", np.random.randint, welp_low, welp_up)
    # Structure initializers: define 'individual' to be an individual
    # Consisting of 50 'attr_bool' elements ('genes')
    toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual,(toolbox.attr_welindx_1, toolbox.attr_welindx_2, toolbox.attr_welindx_3, toolbox.attr_welindx_4, toolbox.attr_welindx_5, toolbox.attr_welindx_6, toolbox.attr_welindx_7, toolbox.attr_welindx_8, toolbox.attr_welindx_9, toolbox.attr_welindx_10, toolbox.attr_welp_1, toolbox.attr_welp_2, toolbox.attr_welp_3, toolbox.attr_welp_4, toolbox.attr_welp_5, toolbox.attr_welp_6, toolbox.attr_welp_7, toolbox.attr_welp_8, toolbox.attr_welp_9, toolbox.attr_welp_10), 1)


    # define the population to be a list of 'individual's
    toolbox.register("population", deap.tools.initRepeat, list, toolbox.individual)

    # ----------
    # Operator registration
    # ----------
    # register the goal / fitness function
    toolbox.register("evaluate", evalObjNSGA_6)

    def mutBenchmark(individual,low,up,std_welidx,indpb):
        # well location
        if random.random() < indpb:
            r,c = individual[0]
            r = r + int(random.gauss(0,std_welidx))
            c = c + int(random.gauss(0,std_welidx))
            if r < low[0][0]:
                r = low[0][0]
            elif r > up[0][1]:
                r = up[0][0]
            if c < low[0][0]:
                c = low[0][0]
            elif c > up[0][1]:
                c = up[0][1]
            individual[0] = (r,c)
        # update each pumping rate
        for i in range(1,len(individual)):
            if random.random() < indpb:
                individual[i] = random.uniform(low[i],up[i])

        return individual
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    # toolbox.register("mutate", tools.mutGaussian, indpb=0.20, mu=10, sigma=10)
    low = [0,0,0,0,0,0,0,0,0,0, welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low]
    up = [np.shape(welx_1)[0]-1,np.shape(welx_2)[0]-1,np.shape(welx_3)[0]-1,np.shape(welx_4)[0]-1,np.shape(welx_5)[0]-1,np.shape(welx_6)[0]-1,np.shape(welx_7)[0]-1,np.shape(welx_8)[0]-1,np.shape(welx_9)[0]-1,np.shape(welx_10)[0]-1,welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up]
    # register the crossover operator
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=low, up=up, eta=0)
    #low = [(0, 0), welp_1_low, welp_2_low, welp_3_low]
    #up  = [(nrow-1, ncol-1), welp_1_up, welp_2_up, welp_3_up]
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=0, indpb=0.1)

    # operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    # k  : number of selected individual
    # nd : non-dominated algorithm to use.
    toolbox.register("select", tools.selNSGA2, nd='standard')
    # }}}

    random.seed(0)

    # create an initial population of 50 individuals (where each individual is a list of integers)
    pop = toolbox.population(n=npop)

    print('check pop')

    print("Start of evolution")
    # Evaluate the entire population
    fitnesses1 = np.zeros((npop,))
    fitnesses2 = np.zeros((npop,))
    order = np.zeros((npop,))

    # multiprocessing
    queue = multiprocessing.Queue()
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    proc = []
    for i, ind in enumerate(invalid_ind):
        p = threading.Thread(target=toolbox.evaluate,
                    args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12], ind[13],ind[14],ind[15],ind[16],ind[17],ind[18], ind[19],queue,processlock,))
        proc.append(p)
        p.start()

    for i, p in enumerate(proc):
        p.join()
        order[i], fitnesses1[i], fitnesses2[i] = queue.get()

    # sort results. because the job results are unordered.
    fitnesses1 = fitnesses1[np.argsort(order)]
    fitnesses2 = fitnesses1[np.argsort(order)]

    # conduct main DEAP loop {{{
    for i in range(npop):
        pop[i].fitness.values = (fitnesses1[i],fitnesses2[i])

    # no actual selection
    pop = toolbox.select(pop, len(pop))
    #offspring = tools.selTournamentDCD(pop,int(npop/4)*4)
    #for ind in offspring:
    #    print(ind.fitness.crowding_dist)

    print("  Evaluated %i individuals" % len(pop))
    g = 0
    #with open(resultsdir + 'ga_gen%03d.txt' % (g), 'w') as fid:
    #    fid.write('index,welx,wely,welp_1,welp_2,welp_3,total_conc,cost1,cost2,cost3\n')
    #    for i in range(npop):
    #        fid.write('%d,%f,%f,%f,%f,%f,%f,%f,%f,%f\n' % (i, welx[pop[i][0]], wely[pop[i][0]], pop[i][1], pop[i][2], pop[i][3], fitnesses1[i], fitnesses2[i]))

    weli1_  = np.zeros((npop,))
    weli2_  = np.zeros((npop,))
    weli3_ = np.zeros((npop,))
    weli4_ = np.zeros((npop,))
    weli5_ = np.zeros((npop,))
    weli6_ = np.zeros((npop,))
    weli7_ = np.zeros((npop,))
    weli8_ = np.zeros((npop,))
    weli9_ = np.zeros((npop,))
    weli10_ = np.zeros((npop,))
    welx1_  = np.zeros((npop,))
    wely1_  = np.zeros((npop,))
    welx2_  = np.zeros((npop,))
    wely2_ = np.zeros((npop,))
    welx3_ = np.zeros((npop,))
    wely3_ = np.zeros((npop,))
    welx4_ = np.zeros((npop,))
    wely4_ = np.zeros((npop,))
    welx5_ = np.zeros((npop,))
    wely5_ = np.zeros((npop,))
    welx6_ = np.zeros((npop,))
    wely6_ = np.zeros((npop,))
    welx7_ = np.zeros((npop,))
    wely7_ = np.zeros((npop,))
    welx8_ = np.zeros((npop,))
    wely8_ = np.zeros((npop,))
    welx9_ = np.zeros((npop,))
    wely9_ = np.zeros((npop,))
    welx10_ = np.zeros((npop,))
    wely10_ = np.zeros((npop,))
    welp1_ = np.zeros((npop,))
    welp2_ = np.zeros((npop,))
    welp3_ = np.zeros((npop,))
    welp4_ = np.zeros((npop,))
    welp5_ = np.zeros((npop,))
    welp6_ = np.zeros((npop,))
    welp7_ = np.zeros((npop,))
    welp8_ = np.zeros((npop,))
    welp9_ = np.zeros((npop,))
    welp10_ = np.zeros((npop,))
    #print(np.shape(xg))

    for i, ind in enumerate(pop):
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
    data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_, welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_, welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data, columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4', 'wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7', 'welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10','welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5','welp_6', 'welp_7', 'welp_8', 'welp_9', 'welp_10','cost1(money)', 'cost2(conc)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))


    # Begin evolution
    for g in range(NGEN):  # {{{
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        #offspring = toolbox.select(pop, len(pop))
        offspring = modules.selTournamentDCD_(pop)
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover and mutation on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):

            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)

            toolbox.mutate(child1)
            toolbox.mutate(child2)
            del child1.fitness.values, child2.fitness.values
                # fitness values of the children must be recalculated later
                # del child1.fitness.values
                # del child2.fitness.values

        # for mutant in offspring:
            # mutate an individual with probability MUTPB
            # toolbox.mutate(mutant)
            # del mutant.fitness.values

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        proc = []
        for i, ind in enumerate(invalid_ind):
            #print('ind[0], ind[1], ind[2], ind[3] = %d, %f, %f, %f'%(ind[0], ind[1], ind[2], ind[3]))
            #print('welc = %d, welr = %d, welp_1 = %f, welp_2 = %f, welp_3 = %f'%(welc[ind[0]], welr[ind[0]], ind[1], ind[2], ind[3]))
            p = threading.Thread(target=toolbox.evaluate,
                        args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12],ind[13],ind[14],ind[15],ind[16],ind[17],ind[18],ind[19],queue,processlock,))
            proc.append(p)
            p.start()

        for i, p in enumerate(proc):
            order[i], fitnesses1[i], fitnesses2[i] = queue.get()

        fitnesses1 = fitnesses1[np.argsort(order)]
        fitnesses2 = fitnesses2[np.argsort(order)]

        print('update offspring fitnessses values')
        for ind, fit1, fit2 in zip(offspring, fitnesses1, fitnesses2):
            ind.fitness.values = (fit1,fit2)

        print("Evaluated %i individuals" % len(invalid_ind))
        # The population is selected by NSGA-2
        pop = toolbox.select(pop+offspring, npop)
        print('   save results.')
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = \
        welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], \
        wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
        data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_,
         welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_,
         welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
        df = pandas.DataFrame(data=data,columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4','wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7','welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10', 'welp_1','welp_2', 'welp_3', 'welp_4', 'welp_5', 'welp_6', 'welp_7', 'welp_8','welp_9', 'welp_10', 'cost1(money)', 'cost2(conc)'])
        df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g+1))
        # }}}

    print("-- End of (successful) evolution --")

    # show elapsed time.
    time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
#}}}
if perform(org, 'Optimization with NSGA-2 in Wonju site_10years'):
    namemf = 'mf'
    namemt3d = 'mt'
    mf_ws = './Remedial_action_3/mf_MODFLOW_text/'
    mt_ws = './Remedial_action_3/mt_MT3D'

    # set working directory
    workdir = './Remedial_action_9/'
    resultsdir = workdir + '/Results/'

    # set parameters
    debug = 0
    weight_conc = 10

    # depending on machine system, executio file should be changed.

    if sys.platform == 'linux': # linux system
        exe_name_mt3d='mt3d-usgs'
    else: # window system.
        exe_name_mt3d='mt3d-usgs_1.1.0_64.exe'

    # remove existed GA results {{{
    f= workdir # first make working dir
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Results/'
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Data/'
    if not os.path.isdir(f):
        os.mkdir(f)
    for f in glob.glob(workdir+'/GA*'):
        if os.path.isdir(f):
           shutil.rmtree(f)
    for f in glob.glob(workdir+'/Results/ga_gen*'):
        if os.path.isfile(f):
            os.remove(f)
    for f in glob.glob(workdir+'/Results/ga_results.txt'):
        if os.path.isfile(f):
            os.remove(f)
    # }}}

    # set GA parameters
    nper = 168
    perlen = [30 for i in range(168)]
    nstp = [1 for j in range(168)]
    steady = [False]

    # initialize multiprocessing with limited cpu
    processlock = multiprocessing.Semaphore(8)

    CXPB = 0.8  # probability of cross in genes.
    MUTPB = 0.1  # probability of mutation
    NGEN = 100   # number of generation for GA.
    npop = 60  # number of population of GA model.

    # check elapsed time
    time_start = time.time()

    # load all models.
    mf = flopy.modflow.Modflow.load('new_w_13yrs_new.mfn', version='mf2005', exe_name='mf2005', model_ws=mf_ws)
    mt = flopy.mt3d.Mt3dms.load('new_w_13yrs_new.nam', version='mt3d-usgs', exe_name=exe_name_mt3d, model_ws=mt_ws, modflowmodel=copy.deepcopy(mf))

    # update Dis for time domain.
    #mf.dis.nper = nper
    #mf.dis.perlen = perlen
    #mf.dis.nstp = nstp
    #mf.dis.steady = steady

    # Set origin of coordinate
    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16

    # Get xy grid
    xg, yg = flopyUtils.getXyGrid(mf, center=1)
    nrow = mf.dis.nrow
    ncol = mf.dis.ncol
    print('show xg shape = ', np.shape(xg))
    print('nrow = %d, ncol = %d' % (nrow, ncol))

    # contaminant area min max
    shpname = './Remedial_action_3/Data/Boundary_polys.shp'
    polygons = geopandas.read_file(shpname)
    # load well locations

    filename_1 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_2 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_3 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_4 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_5 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_6 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_7 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_8 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_9 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_10 = './Remedial_action_3/Data/Observation_well.xlsx'
    df_1 = pandas.read_excel(filename_1, sheet_name='Sheet1')
    df_2 = pandas.read_excel(filename_2, sheet_name='Sheet1')
    df_3 = pandas.read_excel(filename_3, sheet_name='Sheet1')
    df_4 = pandas.read_excel(filename_4, sheet_name='Sheet1')
    df_5 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_6 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_7 = pandas.read_excel(filename_7, sheet_name='Sheet1')
    df_8 = pandas.read_excel(filename_8, sheet_name='Sheet1')
    df_9 = pandas.read_excel(filename_9, sheet_name='Sheet1')
    df_10 = pandas.read_excel(filename_10, sheet_name='Sheet1')
    welx_1 = df_1['X']
    wely_1 = df_1['Y']
    welx_2 = df_2['X']
    wely_2 = df_2['Y']
    welx_3 = df_3['X']
    wely_3 = df_3['Y']
    welx_4 = df_4['X']
    wely_4 = df_4['Y']
    welx_5 = df_5['X']
    wely_5 = df_5['Y']
    welx_6 = df_6['X']
    wely_6 = df_6['Y']
    welx_7 = df_7['X']
    wely_7 = df_7['Y']
    welx_8 = df_8['X']
    wely_8 = df_8['Y']
    welx_9 = df_9['X']
    wely_9 = df_9['Y']
    welx_10 = df_10['X']
    wely_10 = df_10['Y']
    welz = np.zeros(np.shape(welx_1))
    well, welr_1, welc_1 = xyz2index(mf, welx_1, wely_1, welz)
    well, welr_2, welc_2 = xyz2index(mf, welx_2, wely_2, welz)
    well, welr_3, welc_3 = xyz2index(mf, welx_3, wely_3, welz)
    well, welr_4, welc_4 = xyz2index(mf, welx_4, wely_4, welz)
    well, welr_5, welc_5 = xyz2index(mf, welx_5, wely_5, welz)
    well, welr_6, welc_6 = xyz2index(mf, welx_6, wely_6, welz)
    well, welr_7, welc_7 = xyz2index(mf, welx_7, wely_7, welz)
    well, welr_8, welc_8 = xyz2index(mf, welx_8, wely_8, welz)
    well, welr_9, welc_9 = xyz2index(mf, welx_9, wely_9, welz)
    well, welr_10, welc_10 = xyz2index(mf, welx_10, wely_10, welz)

    # get well index
    #print('wel x,y shape = ', np.shape(welx_1))

    # DEAP individual Data type initialze {{{
    deap.creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
    deap.creator.create("Individual", np.ndarray, fitness=deap.creator.FitnessMin)

    # Creating toolbox to use DEAP toolbox
    toolbox = deap.base.Toolbox()

    # Attribute generator: define 'attr_bool' to be an attribute ('gene')
    #    attr_welr : row index of pumping well.
    #    attr_welc : column index of pumping well.
    #    attr_welp : pumping rate for "WEL" package.
    welp_low = 1
    welp_up = 100
    def randwelidx(nrow_low, nrow_up, ncol_low, ncol_up):
        r = random.randint(nrow_low,nrow_up)
        c = random.randint(ncol_low, ncol_up)
        return r,c
    #toolbox.register("attr_welindx", randwelidx, 0, nrow-1, 0, ncol-1)
    toolbox.register("attr_welindx_1", np.random.randint, 0, np.shape(welc_1)[0]-1)
    toolbox.register("attr_welindx_2", np.random.randint, 0, np.shape(welc_2)[0]-1)
    toolbox.register("attr_welindx_3", np.random.randint, 0, np.shape(welc_3)[0]-1)
    toolbox.register("attr_welindx_4", np.random.randint, 0, np.shape(welc_4)[0]-1)
    toolbox.register("attr_welindx_5", np.random.randint, 0, np.shape(welc_5)[0]-1)
    toolbox.register("attr_welindx_6", np.random.randint, 0, np.shape(welc_6)[0] - 1)
    toolbox.register("attr_welindx_7", np.random.randint, 0, np.shape(welc_7)[0] - 1)
    toolbox.register("attr_welindx_8", np.random.randint, 0, np.shape(welc_8)[0] - 1)
    toolbox.register("attr_welindx_9", np.random.randint, 0, np.shape(welc_9)[0] - 1)
    toolbox.register("attr_welindx_10", np.random.randint, 0, np.shape(welc_10)[0] - 1)
    toolbox.register("attr_welp_1", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_2", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_3", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_4", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_5", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_6", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_7", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_8", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_9", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_10", np.random.randint, welp_low, welp_up)
    # Structure initializers: define 'individual' to be an individual
    # Consisting of 50 'attr_bool' elements ('genes')
    toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual,(toolbox.attr_welindx_1, toolbox.attr_welindx_2, toolbox.attr_welindx_3, toolbox.attr_welindx_4, toolbox.attr_welindx_5, toolbox.attr_welindx_6, toolbox.attr_welindx_7, toolbox.attr_welindx_8, toolbox.attr_welindx_9, toolbox.attr_welindx_10, toolbox.attr_welp_1, toolbox.attr_welp_2, toolbox.attr_welp_3, toolbox.attr_welp_4, toolbox.attr_welp_5, toolbox.attr_welp_6, toolbox.attr_welp_7, toolbox.attr_welp_8, toolbox.attr_welp_9, toolbox.attr_welp_10), 1)


    # define the population to be a list of 'individual's
    toolbox.register("population", deap.tools.initRepeat, list, toolbox.individual)

    # ----------
    # Operator registration
    # ----------
    # register the goal / fitness function
    toolbox.register("evaluate", evalObjNSGA_8)

    def mutBenchmark(individual,low,up,std_welidx,indpb):
        # well location
        if random.random() < indpb:
            r,c = individual[0]
            r = r + int(random.gauss(0,std_welidx))
            c = c + int(random.gauss(0,std_welidx))
            if r < low[0][0]:
                r = low[0][0]
            elif r > up[0][1]:
                r = up[0][0]
            if c < low[0][0]:
                c = low[0][0]
            elif c > up[0][1]:
                c = up[0][1]
            individual[0] = (r,c)
        # update each pumping rate
        for i in range(1,len(individual)):
            if random.random() < indpb:
                individual[i] = random.uniform(low[i],up[i])

        return individual
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    # toolbox.register("mutate", tools.mutGaussian, indpb=0.20, mu=10, sigma=10)
    low = [0,0,0,0,0,0,0,0,0,0, welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low]
    up = [np.shape(welx_1)[0]-1,np.shape(welx_2)[0]-1,np.shape(welx_3)[0]-1,np.shape(welx_4)[0]-1,np.shape(welx_5)[0]-1,np.shape(welx_6)[0]-1,np.shape(welx_7)[0]-1,np.shape(welx_8)[0]-1,np.shape(welx_9)[0]-1,np.shape(welx_10)[0]-1,welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up]
    # register the crossover operator
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=low, up=up, eta=0)
    #low = [(0, 0), welp_1_low, welp_2_low, welp_3_low]
    #up  = [(nrow-1, ncol-1), welp_1_up, welp_2_up, welp_3_up]
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=0, indpb=0.1)

    # operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    # k  : number of selected individual
    # nd : non-dominated algorithm to use.
    toolbox.register("select", tools.selNSGA2, nd='standard')
    # }}}

    random.seed(0)

    # create an initial population of 50 individuals (where each individual is a list of integers)
    pop = toolbox.population(n=npop)

    print('check pop')

    print("Start of evolution")
    # Evaluate the entire population
    fitnesses1 = np.zeros((npop,))
    fitnesses2 = np.zeros((npop,))
    order = np.zeros((npop,))

    # multiprocessing
    queue = multiprocessing.Queue()
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    proc = []
    for i, ind in enumerate(invalid_ind):
        p = threading.Thread(target=toolbox.evaluate,
                    args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12], ind[13],ind[14],ind[15],ind[16],ind[17],ind[18], ind[19],queue,processlock,))
        proc.append(p)
        p.start()

    for i, p in enumerate(proc):
        p.join()
        order[i], fitnesses1[i], fitnesses2[i] = queue.get()

    # sort results. because the job results are unordered.
    fitnesses1 = fitnesses1[np.argsort(order)]
    fitnesses2 = fitnesses1[np.argsort(order)]

    # conduct main DEAP loop {{{
    for i in range(npop):
        pop[i].fitness.values = (fitnesses1[i],fitnesses2[i])

    # no actual selection
    pop = toolbox.select(pop, len(pop))
    #offspring = tools.selTournamentDCD(pop,int(npop/4)*4)
    #for ind in offspring:
    #    print(ind.fitness.crowding_dist)

    print("  Evaluated %i individuals" % len(pop))
    g = 0
    #with open(resultsdir + 'ga_gen%03d.txt' % (g), 'w') as fid:
    #    fid.write('index,welx,wely,welp_1,welp_2,welp_3,total_conc,cost1,cost2,cost3\n')
    #    for i in range(npop):
    #        fid.write('%d,%f,%f,%f,%f,%f,%f,%f,%f,%f\n' % (i, welx[pop[i][0]], wely[pop[i][0]], pop[i][1], pop[i][2], pop[i][3], fitnesses1[i], fitnesses2[i]))

    weli1_  = np.zeros((npop,))
    weli2_  = np.zeros((npop,))
    weli3_ = np.zeros((npop,))
    weli4_ = np.zeros((npop,))
    weli5_ = np.zeros((npop,))
    weli6_ = np.zeros((npop,))
    weli7_ = np.zeros((npop,))
    weli8_ = np.zeros((npop,))
    weli9_ = np.zeros((npop,))
    weli10_ = np.zeros((npop,))
    welx1_  = np.zeros((npop,))
    wely1_  = np.zeros((npop,))
    welx2_  = np.zeros((npop,))
    wely2_ = np.zeros((npop,))
    welx3_ = np.zeros((npop,))
    wely3_ = np.zeros((npop,))
    welx4_ = np.zeros((npop,))
    wely4_ = np.zeros((npop,))
    welx5_ = np.zeros((npop,))
    wely5_ = np.zeros((npop,))
    welx6_ = np.zeros((npop,))
    wely6_ = np.zeros((npop,))
    welx7_ = np.zeros((npop,))
    wely7_ = np.zeros((npop,))
    welx8_ = np.zeros((npop,))
    wely8_ = np.zeros((npop,))
    welx9_ = np.zeros((npop,))
    wely9_ = np.zeros((npop,))
    welx10_ = np.zeros((npop,))
    wely10_ = np.zeros((npop,))
    welp1_ = np.zeros((npop,))
    welp2_ = np.zeros((npop,))
    welp3_ = np.zeros((npop,))
    welp4_ = np.zeros((npop,))
    welp5_ = np.zeros((npop,))
    welp6_ = np.zeros((npop,))
    welp7_ = np.zeros((npop,))
    welp8_ = np.zeros((npop,))
    welp9_ = np.zeros((npop,))
    welp10_ = np.zeros((npop,))
    #print(np.shape(xg))

    for i, ind in enumerate(pop):
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
    data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_, welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_, welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data, columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4', 'wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7', 'welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10','welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5','welp_6', 'welp_7', 'welp_8', 'welp_9', 'welp_10','cost1(money)', 'cost2(conc)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))


    # Begin evolution
    for g in range(NGEN):  # {{{
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        #offspring = toolbox.select(pop, len(pop))
        offspring = modules.selTournamentDCD_(pop)
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover and mutation on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):

            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)

            toolbox.mutate(child1)
            toolbox.mutate(child2)
            del child1.fitness.values, child2.fitness.values
                # fitness values of the children must be recalculated later
                # del child1.fitness.values
                # del child2.fitness.values

        # for mutant in offspring:
            # mutate an individual with probability MUTPB
            # toolbox.mutate(mutant)
            # del mutant.fitness.values

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        proc = []
        for i, ind in enumerate(invalid_ind):
            #print('ind[0], ind[1], ind[2], ind[3] = %d, %f, %f, %f'%(ind[0], ind[1], ind[2], ind[3]))
            #print('welc = %d, welr = %d, welp_1 = %f, welp_2 = %f, welp_3 = %f'%(welc[ind[0]], welr[ind[0]], ind[1], ind[2], ind[3]))
            p = threading.Thread(target=toolbox.evaluate,
                        args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12],ind[13],ind[14],ind[15],ind[16],ind[17],ind[18],ind[19],queue,processlock,))
            proc.append(p)
            p.start()

        for i, p in enumerate(proc):
            order[i], fitnesses1[i], fitnesses2[i] = queue.get()

        fitnesses1 = fitnesses1[np.argsort(order)]
        fitnesses2 = fitnesses2[np.argsort(order)]

        print('update offspring fitnessses values')
        for ind, fit1, fit2 in zip(offspring, fitnesses1, fitnesses2):
            ind.fitness.values = (fit1,fit2)

        print("Evaluated %i individuals" % len(invalid_ind))
        # The population is selected by NSGA-2
        pop = toolbox.select(pop+offspring, npop)
        print('   save results.')
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = \
        welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], \
        wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
        data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_,
         welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_,
         welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
        df = pandas.DataFrame(data=data,columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4','wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7','welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10', 'welp_1','welp_2', 'welp_3', 'welp_4', 'welp_5', 'welp_6', 'welp_7', 'welp_8','welp_9', 'welp_10', 'cost1(money)', 'cost2(conc)'])
        df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g+1))
        # }}}

    print("-- End of (successful) evolution --")

    # show elapsed time.
    time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
#}}}
if perform(org, 'Optimization with NSGA-2 in Wonju site_11years'):
    namemf = 'mf'
    namemt3d = 'mt'
    mf_ws = './Remedial_action_3/mf_MODFLOW_text/'
    mt_ws = './Remedial_action_3/mt_MT3D'

    # set working directory
    workdir = './Remedial_action_10/'
    resultsdir = workdir + '/Results/'

    # set parameters
    debug = 0
    weight_conc = 10

    # depending on machine system, executio file should be changed.

    if sys.platform == 'linux': # linux system
        exe_name_mt3d='mt3d-usgs'
    else: # window system.
        exe_name_mt3d='mt3d-usgs_1.1.0_64.exe'

    # remove existed GA results {{{
    f= workdir # first make working dir
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Results/'
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Data/'
    if not os.path.isdir(f):
        os.mkdir(f)
    for f in glob.glob(workdir+'/GA*'):
        if os.path.isdir(f):
           shutil.rmtree(f)
    for f in glob.glob(workdir+'/Results/ga_gen*'):
        if os.path.isfile(f):
            os.remove(f)
    for f in glob.glob(workdir+'/Results/ga_results.txt'):
        if os.path.isfile(f):
            os.remove(f)
    # }}}

    # set GA parameters
    nper = 168
    perlen = [30 for i in range(168)]
    nstp = [1 for j in range(168)]
    steady = [False]

    # initialize multiprocessing with limited cpu
    processlock = multiprocessing.Semaphore(8)

    CXPB = 0.8  # probability of cross in genes.
    MUTPB = 0.1  # probability of mutation
    NGEN = 100   # number of generation for GA.
    npop = 60  # number of population of GA model.

    # check elapsed time
    time_start = time.time()

    # load all models.
    mf = flopy.modflow.Modflow.load('new_w_13yrs_new.mfn', version='mf2005', exe_name='mf2005', model_ws=mf_ws)
    mt = flopy.mt3d.Mt3dms.load('new_w_13yrs_new.nam', version='mt3d-usgs', exe_name=exe_name_mt3d, model_ws=mt_ws, modflowmodel=copy.deepcopy(mf))

    # update Dis for time domain.
    #mf.dis.nper = nper
    #mf.dis.perlen = perlen
    #mf.dis.nstp = nstp
    #mf.dis.steady = steady

    # Set origin of coordinate
    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16

    # Get xy grid
    xg, yg = flopyUtils.getXyGrid(mf, center=1)
    nrow = mf.dis.nrow
    ncol = mf.dis.ncol
    print('show xg shape = ', np.shape(xg))
    print('nrow = %d, ncol = %d' % (nrow, ncol))

    # contaminant area min max
    shpname = './Remedial_action_3/Data/Boundary_polys.shp'
    polygons = geopandas.read_file(shpname)
    # load well locations

    filename_1 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_2 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_3 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_4 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_5 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_6 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_7 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_8 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_9 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_10 = './Remedial_action_3/Data/Observation_well.xlsx'
    df_1 = pandas.read_excel(filename_1, sheet_name='Sheet1')
    df_2 = pandas.read_excel(filename_2, sheet_name='Sheet1')
    df_3 = pandas.read_excel(filename_3, sheet_name='Sheet1')
    df_4 = pandas.read_excel(filename_4, sheet_name='Sheet1')
    df_5 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_6 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_7 = pandas.read_excel(filename_7, sheet_name='Sheet1')
    df_8 = pandas.read_excel(filename_8, sheet_name='Sheet1')
    df_9 = pandas.read_excel(filename_9, sheet_name='Sheet1')
    df_10 = pandas.read_excel(filename_10, sheet_name='Sheet1')
    welx_1 = df_1['X']
    wely_1 = df_1['Y']
    welx_2 = df_2['X']
    wely_2 = df_2['Y']
    welx_3 = df_3['X']
    wely_3 = df_3['Y']
    welx_4 = df_4['X']
    wely_4 = df_4['Y']
    welx_5 = df_5['X']
    wely_5 = df_5['Y']
    welx_6 = df_6['X']
    wely_6 = df_6['Y']
    welx_7 = df_7['X']
    wely_7 = df_7['Y']
    welx_8 = df_8['X']
    wely_8 = df_8['Y']
    welx_9 = df_9['X']
    wely_9 = df_9['Y']
    welx_10 = df_10['X']
    wely_10 = df_10['Y']
    welz = np.zeros(np.shape(welx_1))
    well, welr_1, welc_1 = xyz2index(mf, welx_1, wely_1, welz)
    well, welr_2, welc_2 = xyz2index(mf, welx_2, wely_2, welz)
    well, welr_3, welc_3 = xyz2index(mf, welx_3, wely_3, welz)
    well, welr_4, welc_4 = xyz2index(mf, welx_4, wely_4, welz)
    well, welr_5, welc_5 = xyz2index(mf, welx_5, wely_5, welz)
    well, welr_6, welc_6 = xyz2index(mf, welx_6, wely_6, welz)
    well, welr_7, welc_7 = xyz2index(mf, welx_7, wely_7, welz)
    well, welr_8, welc_8 = xyz2index(mf, welx_8, wely_8, welz)
    well, welr_9, welc_9 = xyz2index(mf, welx_9, wely_9, welz)
    well, welr_10, welc_10 = xyz2index(mf, welx_10, wely_10, welz)

    # get well index
    #print('wel x,y shape = ', np.shape(welx_1))

    # DEAP individual Data type initialze {{{
    deap.creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
    deap.creator.create("Individual", np.ndarray, fitness=deap.creator.FitnessMin)

    # Creating toolbox to use DEAP toolbox
    toolbox = deap.base.Toolbox()

    # Attribute generator: define 'attr_bool' to be an attribute ('gene')
    #    attr_welr : row index of pumping well.
    #    attr_welc : column index of pumping well.
    #    attr_welp : pumping rate for "WEL" package.
    welp_low = 1
    welp_up = 100
    def randwelidx(nrow_low, nrow_up, ncol_low, ncol_up):
        r = random.randint(nrow_low,nrow_up)
        c = random.randint(ncol_low, ncol_up)
        return r,c
    #toolbox.register("attr_welindx", randwelidx, 0, nrow-1, 0, ncol-1)
    toolbox.register("attr_welindx_1", np.random.randint, 0, np.shape(welc_1)[0]-1)
    toolbox.register("attr_welindx_2", np.random.randint, 0, np.shape(welc_2)[0]-1)
    toolbox.register("attr_welindx_3", np.random.randint, 0, np.shape(welc_3)[0]-1)
    toolbox.register("attr_welindx_4", np.random.randint, 0, np.shape(welc_4)[0]-1)
    toolbox.register("attr_welindx_5", np.random.randint, 0, np.shape(welc_5)[0]-1)
    toolbox.register("attr_welindx_6", np.random.randint, 0, np.shape(welc_6)[0] - 1)
    toolbox.register("attr_welindx_7", np.random.randint, 0, np.shape(welc_7)[0] - 1)
    toolbox.register("attr_welindx_8", np.random.randint, 0, np.shape(welc_8)[0] - 1)
    toolbox.register("attr_welindx_9", np.random.randint, 0, np.shape(welc_9)[0] - 1)
    toolbox.register("attr_welindx_10", np.random.randint, 0, np.shape(welc_10)[0] - 1)
    toolbox.register("attr_welp_1", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_2", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_3", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_4", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_5", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_6", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_7", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_8", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_9", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_10", np.random.randint, welp_low, welp_up)
    # Structure initializers: define 'individual' to be an individual
    # Consisting of 50 'attr_bool' elements ('genes')
    toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual,(toolbox.attr_welindx_1, toolbox.attr_welindx_2, toolbox.attr_welindx_3, toolbox.attr_welindx_4, toolbox.attr_welindx_5, toolbox.attr_welindx_6, toolbox.attr_welindx_7, toolbox.attr_welindx_8, toolbox.attr_welindx_9, toolbox.attr_welindx_10, toolbox.attr_welp_1, toolbox.attr_welp_2, toolbox.attr_welp_3, toolbox.attr_welp_4, toolbox.attr_welp_5, toolbox.attr_welp_6, toolbox.attr_welp_7, toolbox.attr_welp_8, toolbox.attr_welp_9, toolbox.attr_welp_10), 1)


    # define the population to be a list of 'individual's
    toolbox.register("population", deap.tools.initRepeat, list, toolbox.individual)

    # ----------
    # Operator registration
    # ----------
    # register the goal / fitness function
    toolbox.register("evaluate", evalObjNSGA_9)

    def mutBenchmark(individual,low,up,std_welidx,indpb):
        # well location
        if random.random() < indpb:
            r,c = individual[0]
            r = r + int(random.gauss(0,std_welidx))
            c = c + int(random.gauss(0,std_welidx))
            if r < low[0][0]:
                r = low[0][0]
            elif r > up[0][1]:
                r = up[0][0]
            if c < low[0][0]:
                c = low[0][0]
            elif c > up[0][1]:
                c = up[0][1]
            individual[0] = (r,c)
        # update each pumping rate
        for i in range(1,len(individual)):
            if random.random() < indpb:
                individual[i] = random.uniform(low[i],up[i])

        return individual
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    # toolbox.register("mutate", tools.mutGaussian, indpb=0.20, mu=10, sigma=10)
    low = [0,0,0,0,0,0,0,0,0,0, welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low]
    up = [np.shape(welx_1)[0]-1,np.shape(welx_2)[0]-1,np.shape(welx_3)[0]-1,np.shape(welx_4)[0]-1,np.shape(welx_5)[0]-1,np.shape(welx_6)[0]-1,np.shape(welx_7)[0]-1,np.shape(welx_8)[0]-1,np.shape(welx_9)[0]-1,np.shape(welx_10)[0]-1,welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up]
    # register the crossover operator
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=low, up=up, eta=0)
    #low = [(0, 0), welp_1_low, welp_2_low, welp_3_low]
    #up  = [(nrow-1, ncol-1), welp_1_up, welp_2_up, welp_3_up]
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=0, indpb=0.1)

    # operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    # k  : number of selected individual
    # nd : non-dominated algorithm to use.
    toolbox.register("select", tools.selNSGA2, nd='standard')
    # }}}

    random.seed(0)

    # create an initial population of 50 individuals (where each individual is a list of integers)
    pop = toolbox.population(n=npop)

    print('check pop')

    print("Start of evolution")
    # Evaluate the entire population
    fitnesses1 = np.zeros((npop,))
    fitnesses2 = np.zeros((npop,))
    order = np.zeros((npop,))

    # multiprocessing
    queue = multiprocessing.Queue()
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    proc = []
    for i, ind in enumerate(invalid_ind):
        p = threading.Thread(target=toolbox.evaluate,
                    args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12], ind[13],ind[14],ind[15],ind[16],ind[17],ind[18], ind[19],queue,processlock,))
        proc.append(p)
        p.start()

    for i, p in enumerate(proc):
        p.join()
        order[i], fitnesses1[i], fitnesses2[i] = queue.get()

    # sort results. because the job results are unordered.
    fitnesses1 = fitnesses1[np.argsort(order)]
    fitnesses2 = fitnesses1[np.argsort(order)]

    # conduct main DEAP loop {{{
    for i in range(npop):
        pop[i].fitness.values = (fitnesses1[i],fitnesses2[i])

    # no actual selection
    pop = toolbox.select(pop, len(pop))
    #offspring = tools.selTournamentDCD(pop,int(npop/4)*4)
    #for ind in offspring:
    #    print(ind.fitness.crowding_dist)

    print("  Evaluated %i individuals" % len(pop))
    g = 0
    #with open(resultsdir + 'ga_gen%03d.txt' % (g), 'w') as fid:
    #    fid.write('index,welx,wely,welp_1,welp_2,welp_3,total_conc,cost1,cost2,cost3\n')
    #    for i in range(npop):
    #        fid.write('%d,%f,%f,%f,%f,%f,%f,%f,%f,%f\n' % (i, welx[pop[i][0]], wely[pop[i][0]], pop[i][1], pop[i][2], pop[i][3], fitnesses1[i], fitnesses2[i]))

    weli1_  = np.zeros((npop,))
    weli2_  = np.zeros((npop,))
    weli3_ = np.zeros((npop,))
    weli4_ = np.zeros((npop,))
    weli5_ = np.zeros((npop,))
    weli6_ = np.zeros((npop,))
    weli7_ = np.zeros((npop,))
    weli8_ = np.zeros((npop,))
    weli9_ = np.zeros((npop,))
    weli10_ = np.zeros((npop,))
    welx1_  = np.zeros((npop,))
    wely1_  = np.zeros((npop,))
    welx2_  = np.zeros((npop,))
    wely2_ = np.zeros((npop,))
    welx3_ = np.zeros((npop,))
    wely3_ = np.zeros((npop,))
    welx4_ = np.zeros((npop,))
    wely4_ = np.zeros((npop,))
    welx5_ = np.zeros((npop,))
    wely5_ = np.zeros((npop,))
    welx6_ = np.zeros((npop,))
    wely6_ = np.zeros((npop,))
    welx7_ = np.zeros((npop,))
    wely7_ = np.zeros((npop,))
    welx8_ = np.zeros((npop,))
    wely8_ = np.zeros((npop,))
    welx9_ = np.zeros((npop,))
    wely9_ = np.zeros((npop,))
    welx10_ = np.zeros((npop,))
    wely10_ = np.zeros((npop,))
    welp1_ = np.zeros((npop,))
    welp2_ = np.zeros((npop,))
    welp3_ = np.zeros((npop,))
    welp4_ = np.zeros((npop,))
    welp5_ = np.zeros((npop,))
    welp6_ = np.zeros((npop,))
    welp7_ = np.zeros((npop,))
    welp8_ = np.zeros((npop,))
    welp9_ = np.zeros((npop,))
    welp10_ = np.zeros((npop,))
    #print(np.shape(xg))

    for i, ind in enumerate(pop):
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
    data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_, welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_, welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data, columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4', 'wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7', 'welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10','welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5','welp_6', 'welp_7', 'welp_8', 'welp_9', 'welp_10','cost1(money)', 'cost2(conc)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))


    # Begin evolution
    for g in range(NGEN):  # {{{
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        #offspring = toolbox.select(pop, len(pop))
        offspring = modules.selTournamentDCD_(pop)
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover and mutation on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):

            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)

            toolbox.mutate(child1)
            toolbox.mutate(child2)
            del child1.fitness.values, child2.fitness.values
                # fitness values of the children must be recalculated later
                # del child1.fitness.values
                # del child2.fitness.values

        # for mutant in offspring:
            # mutate an individual with probability MUTPB
            # toolbox.mutate(mutant)
            # del mutant.fitness.values

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        proc = []
        for i, ind in enumerate(invalid_ind):
            #print('ind[0], ind[1], ind[2], ind[3] = %d, %f, %f, %f'%(ind[0], ind[1], ind[2], ind[3]))
            #print('welc = %d, welr = %d, welp_1 = %f, welp_2 = %f, welp_3 = %f'%(welc[ind[0]], welr[ind[0]], ind[1], ind[2], ind[3]))
            p = threading.Thread(target=toolbox.evaluate,
                        args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12],ind[13],ind[14],ind[15],ind[16],ind[17],ind[18],ind[19],queue,processlock,))
            proc.append(p)
            p.start()

        for i, p in enumerate(proc):
            order[i], fitnesses1[i], fitnesses2[i] = queue.get()

        fitnesses1 = fitnesses1[np.argsort(order)]
        fitnesses2 = fitnesses2[np.argsort(order)]

        print('update offspring fitnessses values')
        for ind, fit1, fit2 in zip(offspring, fitnesses1, fitnesses2):
            ind.fitness.values = (fit1,fit2)

        print("Evaluated %i individuals" % len(invalid_ind))
        # The population is selected by NSGA-2
        pop = toolbox.select(pop+offspring, npop)
        print('   save results.')
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = \
        welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], \
        wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
        data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_,
         welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_,
         welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
        df = pandas.DataFrame(data=data,columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4','wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7','welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10', 'welp_1','welp_2', 'welp_3', 'welp_4', 'welp_5', 'welp_6', 'welp_7', 'welp_8','welp_9', 'welp_10', 'cost1(money)', 'cost2(conc)'])
        df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g+1))
        # }}}

    print("-- End of (successful) evolution --")

    # show elapsed time.
    time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
#}}}
if perform(org, 'Optimization with NSGA-2 in Wonju site_PA'):# {{{
    namemf = 'mf'
    namemt3d = 'mt'
    mf_ws = './Remedial_action_3/mf_MODFLOW_text/'
    mt_ws = './Remedial_action_3/mt_MT3D'

    # set working directory
    workdir = './Remedial_action_5/'
    resultsdir = workdir + '/Results/'

    # set parameters
    debug = 0
    weight_conc = 10

    # depending on machine system, executio file should be changed.

    if sys.platform == 'linux': # linux system
        exe_name_mt3d='mt3d-usgs'
    else: # window system.
        exe_name_mt3d='mt3d-usgs_1.1.0_64.exe'

    # remove existed GA results {{{
    f= workdir # first make working dir
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Results/'
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Data/'
    if not os.path.isdir(f):
        os.mkdir(f)
    for f in glob.glob(workdir+'/GA*'):
        if os.path.isdir(f):
           shutil.rmtree(f)
    for f in glob.glob(workdir+'/Results/ga_gen*'):
        if os.path.isfile(f):
            os.remove(f)
    for f in glob.glob(workdir+'/Results/ga_results.txt'):
        if os.path.isfile(f):
            os.remove(f)
    # }}}

    # set GA parameters
    nper = 168
    perlen = [30 for i in range(168)]
    nstp = [1 for j in range(168)]
    steady = [False]

    # initialize multiprocessing with limited cpu
    #processlock = multiprocessing.Semaphore(8)

    CXPB = 0.8  # probability of cross in genes.
    MUTPB = 0.1  # probability of mutation
    NGEN = 100   # number of generation for GA.
    npop = 60  # number of population of GA model.

    # check elapsed time
    time_start = time.time()

    # load all models.
    mf = flopy.modflow.Modflow.load('new_w_13yrs_new.mfn', version='mf2005', exe_name='mf2005', model_ws=mf_ws)
    mt = flopy.mt3d.Mt3dms.load('new_w_13yrs_new.nam', version='mt3d-usgs', exe_name=exe_name_mt3d, model_ws=mt_ws, modflowmodel=copy.deepcopy(mf))

    # update Dis for time domain.
    #mf.dis.nper = nper
    #mf.dis.perlen = perlen
    #mf.dis.nstp = nstp
    #mf.dis.steady = steady

    # Set origin of coordinate
    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16

    # Get xy grid
    xg, yg = flopyUtils.getXyGrid(mf, center=1)
    nrow = mf.dis.nrow
    ncol = mf.dis.ncol
    print('show xg shape = ', np.shape(xg))
    print('nrow = %d, ncol = %d' % (nrow, ncol))

    # contaminant area min max
    shpname = './Remedial_action_3/Data/Boundary_polys.shp'
    polygons = geopandas.read_file(shpname)
    # load well locations

    filename_1 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_2 = './Remedial_action_3/Data/Observation_well.xlsx'
    df_1 = pandas.read_excel(filename_1, sheet_name='Sheet1')
    df_2 = pandas.read_excel(filename_2, sheet_name='Sheet1')
    welx_1 = df_1['X']
    wely_1 = df_1['Y']
    welx_2 = df_2['X']
    wely_2 = df_2['Y']
    welz = np.zeros(np.shape(welx_1))
    well, welr_1, welc_1 = xyz2index(mf, welx_1, wely_1, welz)
    well, welr_2, welc_2 = xyz2index(mf, welx_2, wely_2, welz)

    # get well index
    #print('wel x,y shape = ', np.shape(welx_1))

    # DEAP individual Data type initialze {{{
    deap.creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
    deap.creator.create("Individual", np.ndarray, fitness=deap.creator.FitnessMin)

    # Creating toolbox to use DEAP toolbox
    toolbox = deap.base.Toolbox()

    # Attribute generator: define 'attr_bool' to be an attribute ('gene')
    #    attr_welr : row index of pumping well.
    #    attr_welc : column index of pumping well.
    #    attr_welp : pumping rate for "WEL" package.
    welp_low = 1
    welp_up = 50
    def randwelidx(nrow_low, nrow_up, ncol_low, ncol_up):
        r = random.randint(nrow_low,nrow_up)
        c = random.randint(ncol_low, ncol_up)
        return r,c
    #toolbox.register("attr_welindx", randwelidx, 0, nrow-1, 0, ncol-1)
    toolbox.register("attr_welindx_1", np.random.randint, 0, np.shape(welc_1)[0]-1)
    toolbox.register("attr_welindx_2", np.random.randint, 0, np.shape(welc_2)[0]-1)
    toolbox.register("attr_welp_1", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_2", np.random.randint, welp_low, welp_up)
    # Structure initializers: define 'individual' to be an individual
    # Consisting of 50 'attr_bool' elements ('genes')
    toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual,(toolbox.attr_welindx_1, toolbox.attr_welindx_2, toolbox.attr_welp_1, toolbox.attr_welp_2), 1)


    # define the population to be a list of 'individual's
    toolbox.register("population", deap.tools.initRepeat, list, toolbox.individual)

    # ----------
    # Operator registration
    # ----------
    # register the goal / fitness function
    toolbox.register("evaluate", evalObjNSGA_4)

    def mutBenchmark(individual,low,up,std_welidx,indpb):
        # well location
        if random.random() < indpb:
            r,c = individual[0]
            r = r + int(random.gauss(0,std_welidx))
            c = c + int(random.gauss(0,std_welidx))
            if r < low[0][0]:
                r = low[0][0]
            elif r > up[0][1]:
                r = up[0][0]
            if c < low[0][0]:
                c = low[0][0]
            elif c > up[0][1]:
                c = up[0][1]
            individual[0] = (r,c)
        # update each pumping rate
        for i in range(1,len(individual)):
            if random.random() < indpb:
                individual[i] = random.uniform(low[i],up[i])

        return individual
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    # toolbox.register("mutate", tools.mutGaussian, indpb=0.20, mu=10, sigma=10)
    low = [0,0, welp_low,welp_low]
    up = [np.shape(welx_1)[0]-1,np.shape(welx_2)[0]-1,welp_up, welp_up]
    # register the crossover operator
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=low, up=up, eta=0)
    #low = [(0, 0), welp_1_low, welp_2_low, welp_3_low]
    #up  = [(nrow-1, ncol-1), welp_1_up, welp_2_up, welp_3_up]
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=0, indpb=0.1)

    # operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    # k  : number of selected individual
    # nd : non-dominated algorithm to use.
    toolbox.register("select", tools.selNSGA2, nd='standard')
    # }}}

    random.seed(0)

    # create an initial population of 50 individuals (where each individual is a list of integers)
    pop = toolbox.population(n=npop)

    print('check pop')

    print("Start of evolution")
    # Evaluate the entire population
    fitnesses1 = np.zeros((npop,))
    fitnesses2 = np.zeros((npop,))
    order = np.zeros((npop,))

    # multiprocessing
    queue = multiprocessing.Queue()
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    proc = []
    for i, ind in enumerate(invalid_ind):
        p = threading.Thread(target=toolbox.evaluate,
                    args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], ind[2],ind[3],queue,))
        proc.append(p)
        p.start()

    for i, p in enumerate(proc):
        p.join()
        order[i], fitnesses1[i], fitnesses2[i] = queue.get()

    # sort results. because the job results are unordered.
    fitnesses1 = fitnesses1[np.argsort(order)]
    fitnesses2 = fitnesses1[np.argsort(order)]

    # conduct main DEAP loop {{{
    for i in range(npop):
        pop[i].fitness.values = (fitnesses1[i],fitnesses2[i])

    # no actual selection
    pop = toolbox.select(pop, len(pop))
    #offspring = tools.selTournamentDCD(pop,int(npop/4)*4)
    #for ind in offspring:
    #    print(ind.fitness.crowding_dist)

    print("  Evaluated %i individuals" % len(pop))
    g = 0
    #with open(resultsdir + 'ga_gen%03d.txt' % (g), 'w') as fid:
    #    fid.write('index,welx,wely,welp_1,welp_2,welp_3,total_conc,cost1,cost2,cost3\n')
    #    for i in range(npop):
    #        fid.write('%d,%f,%f,%f,%f,%f,%f,%f,%f,%f\n' % (i, welx[pop[i][0]], wely[pop[i][0]], pop[i][1], pop[i][2], pop[i][3], fitnesses1[i], fitnesses2[i]))

    weli1_  = np.zeros((npop,))
    weli2_  = np.zeros((npop,))
    welx1_  = np.zeros((npop,))
    wely1_  = np.zeros((npop,))
    welx2_  = np.zeros((npop,))
    wely2_ = np.zeros((npop,))
    welp1_ = np.zeros((npop,))
    welp2_ = np.zeros((npop,))
    #print(np.shape(xg))

    for i, ind in enumerate(pop):
        weli1_[i], weli2_[i], welp1_[i], welp2_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]]
    data = np.transpose([welx1_, wely1_, welx2_, wely2_, welp1_, welp2_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data, columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welp_1', 'welp_2','cost1(money)', 'cost2(conc)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))


    # Begin evolution
    for g in range(NGEN):  # {{{
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        #offspring = toolbox.select(pop, len(pop))
        offspring = modules.selTournamentDCD_(pop)
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover and mutation on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):

            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)

            toolbox.mutate(child1)
            toolbox.mutate(child2)
            del child1.fitness.values, child2.fitness.values
                # fitness values of the children must be recalculated later
                # del child1.fitness.values
                # del child2.fitness.values

        # for mutant in offspring:
            # mutate an individual with probability MUTPB
            # toolbox.mutate(mutant)
            # del mutant.fitness.values

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        proc = []
        for i, ind in enumerate(invalid_ind):
            #print('ind[0], ind[1], ind[2], ind[3] = %d, %f, %f, %f'%(ind[0], ind[1], ind[2], ind[3]))
            #print('welc = %d, welr = %d, welp_1 = %f, welp_2 = %f, welp_3 = %f'%(welc[ind[0]], welr[ind[0]], ind[1], ind[2], ind[3]))
            p = threading.Thread(target=toolbox.evaluate,
                        args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], ind[2],ind[3],queue))
            proc.append(p)
            p.start()

        for i, p in enumerate(proc):
            order[i], fitnesses1[i], fitnesses2[i] = queue.get()

        fitnesses1 = fitnesses1[np.argsort(order)]
        fitnesses2 = fitnesses2[np.argsort(order)]

        print('update offspring fitnessses values')
        for ind, fit1, fit2 in zip(offspring, fitnesses1, fitnesses2):
            ind.fitness.values = (fit1,fit2)

        print("Evaluated %i individuals" % len(invalid_ind))
        # The population is selected by NSGA-2
        pop = toolbox.select(pop+offspring, npop)
        print('   save results.')
        weli1_[i], weli2_[i], welp1_[i], welp2_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]]
        data = np.transpose([welx1_, wely1_, welx2_, wely2_, welp1_, welp2_, fitnesses1, fitnesses2])
        df = pandas.DataFrame(data=data,columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welp_1','welp_2', 'cost1(money)', 'cost2(conc)'])
        df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g+1))
        # }}}

    print("-- End of (successful) evolution --")

    # show elapsed time.
    time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
#}}}
if perform(org, 'Optimization with NSGA-2 in Wonju site_8years'):
    namemf = 'mf'
    namemt3d = 'mt'
    mf_ws = './Remedial_action_3/mf_MODFLOW_text/'
    mt_ws = './Remedial_action_3/mt_MT3D'

    # set working directory
    workdir = './Remedial_action_11/'
    resultsdir = workdir + '/Results/'

    # set parameters
    debug = 0
    weight_conc = 10

    # depending on machine system, executio file should be changed.

    if sys.platform == 'linux': # linux system
        exe_name_mt3d='mt3d-usgs'
    else: # window system.
        exe_name_mt3d='mt3d-usgs_1.1.0_64.exe'

    # remove existed GA results {{{
    f= workdir # first make working dir
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Results/'
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Data/'
    if not os.path.isdir(f):
        os.mkdir(f)
    for f in glob.glob(workdir+'/GA*'):
        if os.path.isdir(f):
           shutil.rmtree(f)
    for f in glob.glob(workdir+'/Results/ga_gen*'):
        if os.path.isfile(f):
            os.remove(f)
    for f in glob.glob(workdir+'/Results/ga_results.txt'):
        if os.path.isfile(f):
            os.remove(f)
    # }}}

    # set GA parameters
    nper = 168
    perlen = [30 for i in range(168)]
    nstp = [1 for j in range(168)]
    steady = [False]

    # initialize multiprocessing with limited cpu
    processlock = multiprocessing.Semaphore(8)

    CXPB = 0.8  # probability of cross in genes.
    MUTPB = 0.1  # probability of mutation
    NGEN = 100   # number of generation for GA.
    npop = 60  # number of population of GA model.

    # check elapsed time
    time_start = time.time()

    # load all models.
    mf = flopy.modflow.Modflow.load('new_w_13yrs_new.mfn', version='mf2005', exe_name='mf2005', model_ws=mf_ws)
    mt = flopy.mt3d.Mt3dms.load('new_w_13yrs_new.nam', version='mt3d-usgs', exe_name=exe_name_mt3d, model_ws=mt_ws, modflowmodel=copy.deepcopy(mf))

    # update Dis for time domain.
    #mf.dis.nper = nper
    #mf.dis.perlen = perlen
    #mf.dis.nstp = nstp
    #mf.dis.steady = steady

    # Set origin of coordinate
    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16

    # Get xy grid
    xg, yg = flopyUtils.getXyGrid(mf, center=1)
    nrow = mf.dis.nrow
    ncol = mf.dis.ncol
    print('show xg shape = ', np.shape(xg))
    print('nrow = %d, ncol = %d' % (nrow, ncol))

    # contaminant area min max
    shpname = './Remedial_action_3/Data/Boundary_polys.shp'
    polygons = geopandas.read_file(shpname)
    # load well locations

    filename_1 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_2 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_3 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_4 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_5 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_6 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_7 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_8 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_9 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_10 = './Remedial_action_3/Data/Observation_well.xlsx'
    df_1 = pandas.read_excel(filename_1, sheet_name='Sheet1')
    df_2 = pandas.read_excel(filename_2, sheet_name='Sheet1')
    df_3 = pandas.read_excel(filename_3, sheet_name='Sheet1')
    df_4 = pandas.read_excel(filename_4, sheet_name='Sheet1')
    df_5 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_6 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_7 = pandas.read_excel(filename_7, sheet_name='Sheet1')
    df_8 = pandas.read_excel(filename_8, sheet_name='Sheet1')
    df_9 = pandas.read_excel(filename_9, sheet_name='Sheet1')
    df_10 = pandas.read_excel(filename_10, sheet_name='Sheet1')
    welx_1 = df_1['X']
    wely_1 = df_1['Y']
    welx_2 = df_2['X']
    wely_2 = df_2['Y']
    welx_3 = df_3['X']
    wely_3 = df_3['Y']
    welx_4 = df_4['X']
    wely_4 = df_4['Y']
    welx_5 = df_5['X']
    wely_5 = df_5['Y']
    welx_6 = df_6['X']
    wely_6 = df_6['Y']
    welx_7 = df_7['X']
    wely_7 = df_7['Y']
    welx_8 = df_8['X']
    wely_8 = df_8['Y']
    welx_9 = df_9['X']
    wely_9 = df_9['Y']
    welx_10 = df_10['X']
    wely_10 = df_10['Y']
    welz = np.zeros(np.shape(welx_1))
    well, welr_1, welc_1 = xyz2index(mf, welx_1, wely_1, welz)
    well, welr_2, welc_2 = xyz2index(mf, welx_2, wely_2, welz)
    well, welr_3, welc_3 = xyz2index(mf, welx_3, wely_3, welz)
    well, welr_4, welc_4 = xyz2index(mf, welx_4, wely_4, welz)
    well, welr_5, welc_5 = xyz2index(mf, welx_5, wely_5, welz)
    well, welr_6, welc_6 = xyz2index(mf, welx_6, wely_6, welz)
    well, welr_7, welc_7 = xyz2index(mf, welx_7, wely_7, welz)
    well, welr_8, welc_8 = xyz2index(mf, welx_8, wely_8, welz)
    well, welr_9, welc_9 = xyz2index(mf, welx_9, wely_9, welz)
    well, welr_10, welc_10 = xyz2index(mf, welx_10, wely_10, welz)

    # get well index
    #print('wel x,y shape = ', np.shape(welx_1))

    # DEAP individual Data type initialze {{{
    deap.creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
    deap.creator.create("Individual", np.ndarray, fitness=deap.creator.FitnessMin)

    # Creating toolbox to use DEAP toolbox
    toolbox = deap.base.Toolbox()

    # Attribute generator: define 'attr_bool' to be an attribute ('gene')
    #    attr_welr : row index of pumping well.
    #    attr_welc : column index of pumping well.
    #    attr_welp : pumping rate for "WEL" package.
    welp_low = 1
    welp_up = 100
    def randwelidx(nrow_low, nrow_up, ncol_low, ncol_up):
        r = random.randint(nrow_low,nrow_up)
        c = random.randint(ncol_low, ncol_up)
        return r,c
    #toolbox.register("attr_welindx", randwelidx, 0, nrow-1, 0, ncol-1)
    toolbox.register("attr_welindx_1", np.random.randint, 0, np.shape(welc_1)[0]-1)
    toolbox.register("attr_welindx_2", np.random.randint, 0, np.shape(welc_2)[0]-1)
    toolbox.register("attr_welindx_3", np.random.randint, 0, np.shape(welc_3)[0]-1)
    toolbox.register("attr_welindx_4", np.random.randint, 0, np.shape(welc_4)[0]-1)
    toolbox.register("attr_welindx_5", np.random.randint, 0, np.shape(welc_5)[0]-1)
    toolbox.register("attr_welindx_6", np.random.randint, 0, np.shape(welc_6)[0] - 1)
    toolbox.register("attr_welindx_7", np.random.randint, 0, np.shape(welc_7)[0] - 1)
    toolbox.register("attr_welindx_8", np.random.randint, 0, np.shape(welc_8)[0] - 1)
    toolbox.register("attr_welindx_9", np.random.randint, 0, np.shape(welc_9)[0] - 1)
    toolbox.register("attr_welindx_10", np.random.randint, 0, np.shape(welc_10)[0] - 1)
    toolbox.register("attr_welp_1", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_2", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_3", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_4", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_5", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_6", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_7", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_8", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_9", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_10", np.random.randint, welp_low, welp_up)
    # Structure initializers: define 'individual' to be an individual
    # Consisting of 50 'attr_bool' elements ('genes')
    toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual,(toolbox.attr_welindx_1, toolbox.attr_welindx_2, toolbox.attr_welindx_3, toolbox.attr_welindx_4, toolbox.attr_welindx_5, toolbox.attr_welindx_6, toolbox.attr_welindx_7, toolbox.attr_welindx_8, toolbox.attr_welindx_9, toolbox.attr_welindx_10, toolbox.attr_welp_1, toolbox.attr_welp_2, toolbox.attr_welp_3, toolbox.attr_welp_4, toolbox.attr_welp_5, toolbox.attr_welp_6, toolbox.attr_welp_7, toolbox.attr_welp_8, toolbox.attr_welp_9, toolbox.attr_welp_10), 1)


    # define the population to be a list of 'individual's
    toolbox.register("population", deap.tools.initRepeat, list, toolbox.individual)

    # ----------
    # Operator registration
    # ----------
    # register the goal / fitness function
    toolbox.register("evaluate", evalObjNSGA_8years)

    def mutBenchmark(individual,low,up,std_welidx,indpb):
        # well location
        if random.random() < indpb:
            r,c = individual[0]
            r = r + int(random.gauss(0,std_welidx))
            c = c + int(random.gauss(0,std_welidx))
            if r < low[0][0]:
                r = low[0][0]
            elif r > up[0][1]:
                r = up[0][0]
            if c < low[0][0]:
                c = low[0][0]
            elif c > up[0][1]:
                c = up[0][1]
            individual[0] = (r,c)
        # update each pumping rate
        for i in range(1,len(individual)):
            if random.random() < indpb:
                individual[i] = random.uniform(low[i],up[i])

        return individual
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    # toolbox.register("mutate", tools.mutGaussian, indpb=0.20, mu=10, sigma=10)
    low = [0,0,0,0,0,0,0,0,0,0, welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low]
    up = [np.shape(welx_1)[0]-1,np.shape(welx_2)[0]-1,np.shape(welx_3)[0]-1,np.shape(welx_4)[0]-1,np.shape(welx_5)[0]-1,np.shape(welx_6)[0]-1,np.shape(welx_7)[0]-1,np.shape(welx_8)[0]-1,np.shape(welx_9)[0]-1,np.shape(welx_10)[0]-1,welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up]
    # register the crossover operator
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=low, up=up, eta=0)
    #low = [(0, 0), welp_1_low, welp_2_low, welp_3_low]
    #up  = [(nrow-1, ncol-1), welp_1_up, welp_2_up, welp_3_up]
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=0, indpb=0.1)

    # operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    # k  : number of selected individual
    # nd : non-dominated algorithm to use.
    toolbox.register("select", tools.selNSGA2, nd='standard')
    # }}}

    random.seed(0)

    # create an initial population of 50 individuals (where each individual is a list of integers)
    pop = toolbox.population(n=npop)

    print('check pop')

    print("Start of evolution")
    # Evaluate the entire population
    fitnesses1 = np.zeros((npop,))
    fitnesses2 = np.zeros((npop,))
    order = np.zeros((npop,))

    # multiprocessing
    queue = multiprocessing.Queue()
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    proc = []
    for i, ind in enumerate(invalid_ind):
        p = threading.Thread(target=toolbox.evaluate,
                    args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12], ind[13],ind[14],ind[15],ind[16],ind[17],ind[18], ind[19],queue,processlock,))
        proc.append(p)
        p.start()

    for i, p in enumerate(proc):
        p.join()
        order[i], fitnesses1[i], fitnesses2[i] = queue.get()

    # sort results. because the job results are unordered.
    fitnesses1 = fitnesses1[np.argsort(order)]
    fitnesses2 = fitnesses1[np.argsort(order)]

    # conduct main DEAP loop {{{
    for i in range(npop):
        pop[i].fitness.values = (fitnesses1[i],fitnesses2[i])

    # no actual selection
    pop = toolbox.select(pop, len(pop))
    #offspring = tools.selTournamentDCD(pop,int(npop/4)*4)
    #for ind in offspring:
    #    print(ind.fitness.crowding_dist)

    print("  Evaluated %i individuals" % len(pop))
    g = 0
    #with open(resultsdir + 'ga_gen%03d.txt' % (g), 'w') as fid:
    #    fid.write('index,welx,wely,welp_1,welp_2,welp_3,total_conc,cost1,cost2,cost3\n')
    #    for i in range(npop):
    #        fid.write('%d,%f,%f,%f,%f,%f,%f,%f,%f,%f\n' % (i, welx[pop[i][0]], wely[pop[i][0]], pop[i][1], pop[i][2], pop[i][3], fitnesses1[i], fitnesses2[i]))

    weli1_  = np.zeros((npop,))
    weli2_  = np.zeros((npop,))
    weli3_ = np.zeros((npop,))
    weli4_ = np.zeros((npop,))
    weli5_ = np.zeros((npop,))
    weli6_ = np.zeros((npop,))
    weli7_ = np.zeros((npop,))
    weli8_ = np.zeros((npop,))
    weli9_ = np.zeros((npop,))
    weli10_ = np.zeros((npop,))
    welx1_  = np.zeros((npop,))
    wely1_  = np.zeros((npop,))
    welx2_  = np.zeros((npop,))
    wely2_ = np.zeros((npop,))
    welx3_ = np.zeros((npop,))
    wely3_ = np.zeros((npop,))
    welx4_ = np.zeros((npop,))
    wely4_ = np.zeros((npop,))
    welx5_ = np.zeros((npop,))
    wely5_ = np.zeros((npop,))
    welx6_ = np.zeros((npop,))
    wely6_ = np.zeros((npop,))
    welx7_ = np.zeros((npop,))
    wely7_ = np.zeros((npop,))
    welx8_ = np.zeros((npop,))
    wely8_ = np.zeros((npop,))
    welx9_ = np.zeros((npop,))
    wely9_ = np.zeros((npop,))
    welx10_ = np.zeros((npop,))
    wely10_ = np.zeros((npop,))
    welp1_ = np.zeros((npop,))
    welp2_ = np.zeros((npop,))
    welp3_ = np.zeros((npop,))
    welp4_ = np.zeros((npop,))
    welp5_ = np.zeros((npop,))
    welp6_ = np.zeros((npop,))
    welp7_ = np.zeros((npop,))
    welp8_ = np.zeros((npop,))
    welp9_ = np.zeros((npop,))
    welp10_ = np.zeros((npop,))
    #print(np.shape(xg))

    for i, ind in enumerate(pop):
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
    data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_, welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_, welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data, columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4', 'wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7', 'welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10','welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5','welp_6', 'welp_7', 'welp_8', 'welp_9', 'welp_10','cost1(money)', 'cost2(conc)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))


    # Begin evolution
    for g in range(NGEN):  # {{{
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        #offspring = toolbox.select(pop, len(pop))
        offspring = modules.selTournamentDCD_(pop)
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover and mutation on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):

            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)

            toolbox.mutate(child1)
            toolbox.mutate(child2)
            del child1.fitness.values, child2.fitness.values
                # fitness values of the children must be recalculated later
                # del child1.fitness.values
                # del child2.fitness.values

        # for mutant in offspring:
            # mutate an individual with probability MUTPB
            # toolbox.mutate(mutant)
            # del mutant.fitness.values

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        proc = []
        for i, ind in enumerate(invalid_ind):
            #print('ind[0], ind[1], ind[2], ind[3] = %d, %f, %f, %f'%(ind[0], ind[1], ind[2], ind[3]))
            #print('welc = %d, welr = %d, welp_1 = %f, welp_2 = %f, welp_3 = %f'%(welc[ind[0]], welr[ind[0]], ind[1], ind[2], ind[3]))
            p = threading.Thread(target=toolbox.evaluate,
                        args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12],ind[13],ind[14],ind[15],ind[16],ind[17],ind[18],ind[19],queue,processlock,))
            proc.append(p)
            p.start()

        for i, p in enumerate(proc):
            order[i], fitnesses1[i], fitnesses2[i] = queue.get()

        fitnesses1 = fitnesses1[np.argsort(order)]
        fitnesses2 = fitnesses2[np.argsort(order)]

        print('update offspring fitnessses values')
        for ind, fit1, fit2 in zip(offspring, fitnesses1, fitnesses2):
            ind.fitness.values = (fit1,fit2)

        print("Evaluated %i individuals" % len(invalid_ind))
        # The population is selected by NSGA-2
        pop = toolbox.select(pop+offspring, npop)
        print('   save results.')
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = \
        welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], \
        wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
        data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_,
         welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_,
         welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
        df = pandas.DataFrame(data=data,columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4','wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7','welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10', 'welp_1','welp_2', 'welp_3', 'welp_4', 'welp_5', 'welp_6', 'welp_7', 'welp_8','welp_9', 'welp_10', 'cost1(money)', 'cost2(conc)'])
        df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g+1))
        # }}}

    print("-- End of (successful) evolution --")

    # show elapsed time.
    time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
#}}}
if perform(org, 'Optimization with NSGA-2 in Wonju site_9years'):
    namemf = 'mf'
    namemt3d = 'mt'
    mf_ws = './Remedial_action_3/mf_MODFLOW_text/'
    mt_ws = './Remedial_action_3/mt_MT3D'

    # set working directory
    workdir = './Remedial_action_12/'
    resultsdir = workdir + '/Results/'

    # set parameters
    debug = 0
    weight_conc = 10

    # depending on machine system, executio file should be changed.

    if sys.platform == 'linux': # linux system
        exe_name_mt3d='mt3d-usgs'
    else: # window system.
        exe_name_mt3d='mt3d-usgs_1.1.0_64.exe'

    # remove existed GA results {{{
    f= workdir # first make working dir
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Results/'
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Data/'
    if not os.path.isdir(f):
        os.mkdir(f)
    for f in glob.glob(workdir+'/GA*'):
        if os.path.isdir(f):
           shutil.rmtree(f)
    for f in glob.glob(workdir+'/Results/ga_gen*'):
        if os.path.isfile(f):
            os.remove(f)
    for f in glob.glob(workdir+'/Results/ga_results.txt'):
        if os.path.isfile(f):
            os.remove(f)
    # }}}

    # set GA parameters
    nper = 168
    perlen = [30 for i in range(168)]
    nstp = [1 for j in range(168)]
    steady = [False]

    # initialize multiprocessing with limited cpu
    processlock = multiprocessing.Semaphore(8)

    CXPB = 0.8  # probability of cross in genes.
    MUTPB = 0.1  # probability of mutation
    NGEN = 100   # number of generation for GA.
    npop = 60  # number of population of GA model.

    # check elapsed time
    time_start = time.time()

    # load all models.
    mf = flopy.modflow.Modflow.load('new_w_13yrs_new.mfn', version='mf2005', exe_name='mf2005', model_ws=mf_ws)
    mt = flopy.mt3d.Mt3dms.load('new_w_13yrs_new.nam', version='mt3d-usgs', exe_name=exe_name_mt3d, model_ws=mt_ws, modflowmodel=copy.deepcopy(mf))

    # update Dis for time domain.
    #mf.dis.nper = nper
    #mf.dis.perlen = perlen
    #mf.dis.nstp = nstp
    #mf.dis.steady = steady

    # Set origin of coordinate
    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16

    # Get xy grid
    xg, yg = flopyUtils.getXyGrid(mf, center=1)
    nrow = mf.dis.nrow
    ncol = mf.dis.ncol
    print('show xg shape = ', np.shape(xg))
    print('nrow = %d, ncol = %d' % (nrow, ncol))

    # contaminant area min max
    shpname = './Remedial_action_3/Data/Boundary_polys.shp'
    polygons = geopandas.read_file(shpname)
    # load well locations

    filename_1 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_2 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_3 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_4 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_5 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_6 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_7 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_8 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_9 = './Remedial_action_3/Data/Observation_well.xlsx'
    filename_10 = './Remedial_action_3/Data/Observation_well.xlsx'
    df_1 = pandas.read_excel(filename_1, sheet_name='Sheet1')
    df_2 = pandas.read_excel(filename_2, sheet_name='Sheet1')
    df_3 = pandas.read_excel(filename_3, sheet_name='Sheet1')
    df_4 = pandas.read_excel(filename_4, sheet_name='Sheet1')
    df_5 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_6 = pandas.read_excel(filename_5, sheet_name='Sheet1')
    df_7 = pandas.read_excel(filename_7, sheet_name='Sheet1')
    df_8 = pandas.read_excel(filename_8, sheet_name='Sheet1')
    df_9 = pandas.read_excel(filename_9, sheet_name='Sheet1')
    df_10 = pandas.read_excel(filename_10, sheet_name='Sheet1')
    welx_1 = df_1['X']
    wely_1 = df_1['Y']
    welx_2 = df_2['X']
    wely_2 = df_2['Y']
    welx_3 = df_3['X']
    wely_3 = df_3['Y']
    welx_4 = df_4['X']
    wely_4 = df_4['Y']
    welx_5 = df_5['X']
    wely_5 = df_5['Y']
    welx_6 = df_6['X']
    wely_6 = df_6['Y']
    welx_7 = df_7['X']
    wely_7 = df_7['Y']
    welx_8 = df_8['X']
    wely_8 = df_8['Y']
    welx_9 = df_9['X']
    wely_9 = df_9['Y']
    welx_10 = df_10['X']
    wely_10 = df_10['Y']
    welz = np.zeros(np.shape(welx_1))
    well, welr_1, welc_1 = xyz2index(mf, welx_1, wely_1, welz)
    well, welr_2, welc_2 = xyz2index(mf, welx_2, wely_2, welz)
    well, welr_3, welc_3 = xyz2index(mf, welx_3, wely_3, welz)
    well, welr_4, welc_4 = xyz2index(mf, welx_4, wely_4, welz)
    well, welr_5, welc_5 = xyz2index(mf, welx_5, wely_5, welz)
    well, welr_6, welc_6 = xyz2index(mf, welx_6, wely_6, welz)
    well, welr_7, welc_7 = xyz2index(mf, welx_7, wely_7, welz)
    well, welr_8, welc_8 = xyz2index(mf, welx_8, wely_8, welz)
    well, welr_9, welc_9 = xyz2index(mf, welx_9, wely_9, welz)
    well, welr_10, welc_10 = xyz2index(mf, welx_10, wely_10, welz)

    # get well index
    #print('wel x,y shape = ', np.shape(welx_1))

    # DEAP individual Data type initialze {{{
    deap.creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
    deap.creator.create("Individual", np.ndarray, fitness=deap.creator.FitnessMin)

    # Creating toolbox to use DEAP toolbox
    toolbox = deap.base.Toolbox()

    # Attribute generator: define 'attr_bool' to be an attribute ('gene')
    #    attr_welr : row index of pumping well.
    #    attr_welc : column index of pumping well.
    #    attr_welp : pumping rate for "WEL" package.
    welp_low = 1
    welp_up = 100
    def randwelidx(nrow_low, nrow_up, ncol_low, ncol_up):
        r = random.randint(nrow_low,nrow_up)
        c = random.randint(ncol_low, ncol_up)
        return r,c
    #toolbox.register("attr_welindx", randwelidx, 0, nrow-1, 0, ncol-1)
    toolbox.register("attr_welindx_1", np.random.randint, 0, np.shape(welc_1)[0]-1)
    toolbox.register("attr_welindx_2", np.random.randint, 0, np.shape(welc_2)[0]-1)
    toolbox.register("attr_welindx_3", np.random.randint, 0, np.shape(welc_3)[0]-1)
    toolbox.register("attr_welindx_4", np.random.randint, 0, np.shape(welc_4)[0]-1)
    toolbox.register("attr_welindx_5", np.random.randint, 0, np.shape(welc_5)[0]-1)
    toolbox.register("attr_welindx_6", np.random.randint, 0, np.shape(welc_6)[0] - 1)
    toolbox.register("attr_welindx_7", np.random.randint, 0, np.shape(welc_7)[0] - 1)
    toolbox.register("attr_welindx_8", np.random.randint, 0, np.shape(welc_8)[0] - 1)
    toolbox.register("attr_welindx_9", np.random.randint, 0, np.shape(welc_9)[0] - 1)
    toolbox.register("attr_welindx_10", np.random.randint, 0, np.shape(welc_10)[0] - 1)
    toolbox.register("attr_welp_1", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_2", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_3", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_4", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_5", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_6", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_7", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_8", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_9", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_10", np.random.randint, welp_low, welp_up)
    # Structure initializers: define 'individual' to be an individual
    # Consisting of 50 'attr_bool' elements ('genes')
    toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual,(toolbox.attr_welindx_1, toolbox.attr_welindx_2, toolbox.attr_welindx_3, toolbox.attr_welindx_4, toolbox.attr_welindx_5, toolbox.attr_welindx_6, toolbox.attr_welindx_7, toolbox.attr_welindx_8, toolbox.attr_welindx_9, toolbox.attr_welindx_10, toolbox.attr_welp_1, toolbox.attr_welp_2, toolbox.attr_welp_3, toolbox.attr_welp_4, toolbox.attr_welp_5, toolbox.attr_welp_6, toolbox.attr_welp_7, toolbox.attr_welp_8, toolbox.attr_welp_9, toolbox.attr_welp_10), 1)


    # define the population to be a list of 'individual's
    toolbox.register("population", deap.tools.initRepeat, list, toolbox.individual)

    # ----------
    # Operator registration
    # ----------
    # register the goal / fitness function
    toolbox.register("evaluate", evalObjNSGA_9years)

    def mutBenchmark(individual,low,up,std_welidx,indpb):
        # well location
        if random.random() < indpb:
            r,c = individual[0]
            r = r + int(random.gauss(0,std_welidx))
            c = c + int(random.gauss(0,std_welidx))
            if r < low[0][0]:
                r = low[0][0]
            elif r > up[0][1]:
                r = up[0][0]
            if c < low[0][0]:
                c = low[0][0]
            elif c > up[0][1]:
                c = up[0][1]
            individual[0] = (r,c)
        # update each pumping rate
        for i in range(1,len(individual)):
            if random.random() < indpb:
                individual[i] = random.uniform(low[i],up[i])

        return individual
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    # toolbox.register("mutate", tools.mutGaussian, indpb=0.20, mu=10, sigma=10)
    low = [0,0,0,0,0,0,0,0,0,0, welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low,welp_low]
    up = [np.shape(welx_1)[0]-1,np.shape(welx_2)[0]-1,np.shape(welx_3)[0]-1,np.shape(welx_4)[0]-1,np.shape(welx_5)[0]-1,np.shape(welx_6)[0]-1,np.shape(welx_7)[0]-1,np.shape(welx_8)[0]-1,np.shape(welx_9)[0]-1,np.shape(welx_10)[0]-1,welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up]
    # register the crossover operator
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=low, up=up, eta=0)
    #low = [(0, 0), welp_1_low, welp_2_low, welp_3_low]
    #up  = [(nrow-1, ncol-1), welp_1_up, welp_2_up, welp_3_up]
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=0, indpb=0.1)

    # operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    # k  : number of selected individual
    # nd : non-dominated algorithm to use.
    toolbox.register("select", tools.selNSGA2, nd='standard')
    # }}}

    random.seed(0)

    # create an initial population of 50 individuals (where each individual is a list of integers)
    pop = toolbox.population(n=npop)

    print('check pop')

    print("Start of evolution")
    # Evaluate the entire population
    fitnesses1 = np.zeros((npop,))
    fitnesses2 = np.zeros((npop,))
    order = np.zeros((npop,))

    # multiprocessing
    queue = multiprocessing.Queue()
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    proc = []
    for i, ind in enumerate(invalid_ind):
        p = threading.Thread(target=toolbox.evaluate,
                    args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12], ind[13],ind[14],ind[15],ind[16],ind[17],ind[18], ind[19],queue,processlock,))
        proc.append(p)
        p.start()

    for i, p in enumerate(proc):
        p.join()
        order[i], fitnesses1[i], fitnesses2[i] = queue.get()

    # sort results. because the job results are unordered.
    fitnesses1 = fitnesses1[np.argsort(order)]
    fitnesses2 = fitnesses1[np.argsort(order)]

    # conduct main DEAP loop {{{
    for i in range(npop):
        pop[i].fitness.values = (fitnesses1[i],fitnesses2[i])

    # no actual selection
    pop = toolbox.select(pop, len(pop))
    #offspring = tools.selTournamentDCD(pop,int(npop/4)*4)
    #for ind in offspring:
    #    print(ind.fitness.crowding_dist)

    print("  Evaluated %i individuals" % len(pop))
    g = 0
    #with open(resultsdir + 'ga_gen%03d.txt' % (g), 'w') as fid:
    #    fid.write('index,welx,wely,welp_1,welp_2,welp_3,total_conc,cost1,cost2,cost3\n')
    #    for i in range(npop):
    #        fid.write('%d,%f,%f,%f,%f,%f,%f,%f,%f,%f\n' % (i, welx[pop[i][0]], wely[pop[i][0]], pop[i][1], pop[i][2], pop[i][3], fitnesses1[i], fitnesses2[i]))

    weli1_  = np.zeros((npop,))
    weli2_  = np.zeros((npop,))
    weli3_ = np.zeros((npop,))
    weli4_ = np.zeros((npop,))
    weli5_ = np.zeros((npop,))
    weli6_ = np.zeros((npop,))
    weli7_ = np.zeros((npop,))
    weli8_ = np.zeros((npop,))
    weli9_ = np.zeros((npop,))
    weli10_ = np.zeros((npop,))
    welx1_  = np.zeros((npop,))
    wely1_  = np.zeros((npop,))
    welx2_  = np.zeros((npop,))
    wely2_ = np.zeros((npop,))
    welx3_ = np.zeros((npop,))
    wely3_ = np.zeros((npop,))
    welx4_ = np.zeros((npop,))
    wely4_ = np.zeros((npop,))
    welx5_ = np.zeros((npop,))
    wely5_ = np.zeros((npop,))
    welx6_ = np.zeros((npop,))
    wely6_ = np.zeros((npop,))
    welx7_ = np.zeros((npop,))
    wely7_ = np.zeros((npop,))
    welx8_ = np.zeros((npop,))
    wely8_ = np.zeros((npop,))
    welx9_ = np.zeros((npop,))
    wely9_ = np.zeros((npop,))
    welx10_ = np.zeros((npop,))
    wely10_ = np.zeros((npop,))
    welp1_ = np.zeros((npop,))
    welp2_ = np.zeros((npop,))
    welp3_ = np.zeros((npop,))
    welp4_ = np.zeros((npop,))
    welp5_ = np.zeros((npop,))
    welp6_ = np.zeros((npop,))
    welp7_ = np.zeros((npop,))
    welp8_ = np.zeros((npop,))
    welp9_ = np.zeros((npop,))
    welp10_ = np.zeros((npop,))
    #print(np.shape(xg))

    for i, ind in enumerate(pop):
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
    data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_, welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_, welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data, columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4', 'wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7', 'welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10','welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5','welp_6', 'welp_7', 'welp_8', 'welp_9', 'welp_10','cost1(money)', 'cost2(conc)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))


    # Begin evolution
    for g in range(NGEN):  # {{{
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        #offspring = toolbox.select(pop, len(pop))
        offspring = modules.selTournamentDCD_(pop)
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover and mutation on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):

            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)

            toolbox.mutate(child1)
            toolbox.mutate(child2)
            del child1.fitness.values, child2.fitness.values
                # fitness values of the children must be recalculated later
                # del child1.fitness.values
                # del child2.fitness.values

        # for mutant in offspring:
            # mutate an individual with probability MUTPB
            # toolbox.mutate(mutant)
            # del mutant.fitness.values

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        proc = []
        for i, ind in enumerate(invalid_ind):
            #print('ind[0], ind[1], ind[2], ind[3] = %d, %f, %f, %f'%(ind[0], ind[1], ind[2], ind[3]))
            #print('welc = %d, welr = %d, welp_1 = %f, welp_2 = %f, welp_3 = %f'%(welc[ind[0]], welr[ind[0]], ind[1], ind[2], ind[3]))
            p = threading.Thread(target=toolbox.evaluate,
                        args=(copy.deepcopy(mf), copy.deepcopy(mt), i, workdir, welr_1[ind[0]], welc_1[ind[0]], welr_2[ind[1]], welc_2[ind[1]], welr_3[ind[2]], welc_3[ind[2]],welr_4[ind[3]], welc_4[ind[3]], welr_5[ind[4]], welc_5[ind[4]], welr_6[ind[5]], welc_6[ind[5]], welr_7[ind[6]], welc_7[ind[6]], welr_8[ind[7]], welc_8[ind[7]], welr_9[ind[8]], welc_9[ind[8]],welr_10[ind[9]], welc_10[ind[9]], ind[10],ind[11],ind[12],ind[13],ind[14],ind[15],ind[16],ind[17],ind[18],ind[19],queue,processlock,))
            proc.append(p)
            p.start()

        for i, p in enumerate(proc):
            order[i], fitnesses1[i], fitnesses2[i] = queue.get()

        fitnesses1 = fitnesses1[np.argsort(order)]
        fitnesses2 = fitnesses2[np.argsort(order)]

        print('update offspring fitnessses values')
        for ind, fit1, fit2 in zip(offspring, fitnesses1, fitnesses2):
            ind.fitness.values = (fit1,fit2)

        print("Evaluated %i individuals" % len(invalid_ind))
        # The population is selected by NSGA-2
        pop = toolbox.select(pop+offspring, npop)
        print('   save results.')
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], weli6_[i], weli7_[i], weli8_[i], weli9_[i], weli10_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i], welx6_[i], wely6_[i], welx7_[i], wely7_[i], welx8_[i], wely8_[i], welx9_[i], wely9_[i], welx10_[i], wely10_[i] = \
        welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]], welx_6[weli6_[i]], \
        wely_6[weli6_[i]], welx_7[weli7_[i]], wely_7[weli7_[i]], welx_8[weli8_[i]], wely_8[weli8_[i]], welx_9[weli9_[i]], wely_9[weli9_[i]], welx_10[weli10_[i]], wely_10[weli10_[i]]
        data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welx6_, wely6_, welx7_, wely7_,
         welx8_, wely8_, welx9_, wely9_, welx10_, wely10_, welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_,
         welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
        df = pandas.DataFrame(data=data,columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4','wely_4', 'welx_5', 'wely_5', 'welx_6', 'wely_6', 'welx_7', 'wely_7','welx_8', 'wely_8', 'welx_9', 'wely_9', 'welx_10', 'wely_10', 'welp_1','welp_2', 'welp_3', 'welp_4', 'welp_5', 'welp_6', 'welp_7', 'welp_8','welp_9', 'welp_10', 'cost1(money)', 'cost2(conc)'])
        df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g+1))
        # }}}

    print("-- End of (successful) evolution --")

    # show elapsed time.
    time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
#}}}
if perform(org, 'Plot figure'):
    namemf = 'new_w_13yrs_new'
    namemt3d = 'new_w_13yrs_new'
    model_ws_1 = './Remedial_action_3/mf_MODFLOW_text'
    model_ws_2 = './Remedial_action_3/mt_MT3D'
    # Load model
    mf = flopy.modflow.Modflow.load(namemf + '.mfn', version='mf2005', exe_name='mf2005', model_ws=model_ws_1)
    data_1 = flopy.utils.binaryfile.UcnFile(model_ws_2+'/MT3D001.UCN')
    #data_2 = flopy.utils.binaryfile.UcnFile(model_ws_1+'/MT3D002.UCN')
    #times = data.get_times()
    # Plot multi-component transport model result -> Time step is 200 days

    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16

    os.chdir('./Remedial_action_3')
    conc_1 = data_1.get_data(totim=1140.0, mflay=0) #2012
    conc_2 = data_1.get_data(totim=1500.0, mflay=0) #2013
    conc_3 = data_1.get_data(totim=1860.0, mflay=0) #2014
    conc_4 = data_1.get_data(totim=2220.0, mflay=0) #2015
    conc_5 = data_1.get_data(totim=2580.0, mflay=0) #2016
    conc_6 = data_1.get_data(totim=2940.0, mflay=0) #2017
    fig, axs = plt.subplots(2,3,figsize=(20,8))
    axs = axs.flatten()
    axs = axs[0]
    pmv = flopy.plot.PlotMapView(mf, ax=ax)
    im = pmv.plot_array(conc_1,cmap=cmcrameri.cm.batlow)

    axs = axs[1]
    pmv = flopy.plot.PlotMapView(mf, ax=ax)
    im = pmv.plot_array(conc_2, cmap=cmcrameri.cm.batlow)

    axs = axs[2]
    pmv = flopy.plot.PlotMapView(mf, ax=ax)
    im = pmv.plot_array(conc_3, cmap=cmcrameri.cm.batlow)

    ax = ax[3]
    pmv = flopy.plot.PlotMapView(mf, ax=ax)
    im = pmv.plot_array(conc_4, cmap=cmcrameri.cm.batlow)

    ax = ax[4]
    pmv = flopy.plot.PlotMapView(mf, ax=ax)
    im = pmv.plot_array(conc_5, cmap=cmcrameri.cm.batlow)

    ax = ax[5]
    pmv = flopy.plot.PlotMapView(mf, ax=ax)
    im = pmv.plot_array(conc_6, cmap=cmcrameri.cm.batlow)

    plt.show()
    '''
        #im = data_1.plot(axes=ax, mflay=0, colorbar = 'TCE (mg/L)', cmap='jet', clabel='TCE (mg/L)',masked_values=[-999],vmin=0,vmax=1)
        #plotFlopy3d(mf, conc_4, title='TCE_2015', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 1])
        ax.scatter(obs['X'].values, obs['Y'].values, 10, marker='^',color='g',label='obs.',edgecolor='k')
        ax.legend()
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        plotFlopy3d(mf, conc_3, title='TCE(2015', fontsize=22, colorbartitle='TCE (mg/L)', caxis=[0, 1])
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)
        plt.xlabel("x(m)", labelpad=12, size=18)
        plt.ylabel("y(m)", labelpad=12, size=18)
        #plt.savefig('TCE(minimum)_200 days', dpi=1000)
        #plt.savefig('TCE(minimum)_400 days', dpi=1000)
        #plt.savefig('TCE(minimum)_600 days', dpi=1000)
        #plt.savefig('TCE(minimum)_800 days', dpi=1000)
        #plt.savefig('TCE(minimum)_final', dpi=1000)
        #plt.savefig('TCE_2015', dpi=600)
        plt.show()
    '''
#}}}
if perform(org, 'Optimization with NSGA-2 in Noseong'):
    namemf = 'mf'
    mf_ws = './Noseong/mf_MODFLOW_text/'

    # set working directory
    workdir = './Noseong/'
    resultsdir = workdir + '/Results/'

    # set parameters
    debug = 0
    weight_conc = 10

    # depending on machine system, executio file should be changed.

    if sys.platform == 'linux': # linux system
        exe_name_mt3d='mt3d-usgs'
    else: # window system.
        exe_name_mt3d='mt3d-usgs_1.1.0_64.exe'

    # remove existed GA results {{{
    f= workdir # first make working dir
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Results/'
    if not os.path.isdir(f):
        os.mkdir(f)
    f = workdir + '/Data/'
    if not os.path.isdir(f):
        os.mkdir(f)
    for f in glob.glob(workdir+'/GA*'):
        if os.path.isdir(f):
           shutil.rmtree(f)
    for f in glob.glob(workdir+'/Results/ga_gen*'):
        if os.path.isfile(f):
            os.remove(f)
    for f in glob.glob(workdir+'/Results/ga_results.txt'):
        if os.path.isfile(f):
            os.remove(f)
    # }}}

    # set GA parameters
    nper = 243
    perlen = [1 for i in range(243)]
    nstp = [1 for j in range(243)]
    steady = [False]

    # initialize multiprocessing with limited cpu
    #processlock = multiprocessing.Semaphore(8)

    CXPB = 0.8  # probability of cross in genes.
    MUTPB = 0.1  # probability of mutation
    NGEN = 40   # number of generation for GA.
    npop = 20  # number of population of GA model.

    # check elapsed time
    time_start = time.time()

    # load all models.
    mf = flopy.modflow.Modflow.load('2layered_mode_trans.mfn', version='mfnwt', exe_name='mfnwt', model_ws=mf_ws)

    # update Dis for time domain.
    #mf.dis.nper = nper
    #mf.dis.perlen = perlen
    #mf.dis.nstp = nstp
    #mf.dis.steady = steady

    # Set origin of coordinate
    fdg.Grid.xoffset = 210681.25677142
    fdg.Grid.yoffset = 303784.88072757

    # Get xy grid
    xg, yg = flopyUtils.getXyGrid(mf, center=1)
    nrow = mf.dis.nrow
    ncol = mf.dis.ncol
    print('show xg shape = ', np.shape(xg))
    print('nrow = %d, ncol = %d' % (nrow, ncol))

    # contaminant area min max
    shpname = './Noseong/Data/boundary_polys.shp'
    polygons = geopandas.read_file(shpname)
    # load well locations

    filename_1 = './Remedial_action/Data/well_location_2.xlsx'
    filename_2 = './Remedial_action/Data/well_location_2.xlsx'
    filename_3 = './Remedial_action/Data/well_location_2.xlsx'
    filename_4 = './Remedial_action/Data/well_location_2.xlsx'
    filename_5 = './Remedial_action/Data/well_location_2.xlsx'
    df_1 = pandas.read_excel(filename_1, sheet_name='source')
    df_2 = pandas.read_excel(filename_2, sheet_name='source')
    df_3 = pandas.read_excel(filename_3, sheet_name='source')
    df_4 = pandas.read_excel(filename_4, sheet_name='source')
    df_5 = pandas.read_excel(filename_5, sheet_name='source')
    welx_1 = df_1['X']
    wely_1 = df_1['Y']
    welx_2 = df_2['X']
    wely_2 = df_2['Y']
    welx_3 = df_3['X']
    wely_3 = df_3['Y']
    welx_4 = df_4['X']
    wely_4 = df_4['Y']
    welx_5 = df_5['X']
    wely_5 = df_5['Y']
    welz = np.zeros(np.shape(welx_1))
    well, welr_1, welc_1 = xyz2index(mf, welx_1, wely_1, welz)
    well, welr_2, welc_2 = xyz2index(mf, welx_2, wely_2, welz)
    well, welr_3, welc_3 = xyz2index(mf, welx_3, wely_3, welz)
    well, welr_4, welc_4 = xyz2index(mf, welx_4, wely_4, welz)
    well, welr_5, welc_5 = xyz2index(mf, welx_5, wely_5, welz)

    # get well index
    #print('wel x,y shape = ', np.shape(welx_1))

    # DEAP individual Data type initialze
    deap.creator.create("FitnessMin", base.Fitness, weights=(-1.0, 1.0))
    deap.creator.create("Individual", np.ndarray, fitness=deap.creator.FitnessMin)

    # Creating toolbox to use DEAP toolbox
    toolbox = deap.base.Toolbox()

    # Attribute generator: define 'attr_bool' to be an attribute ('gene')
    #    attr_welr : row index of pumping well.
    #    attr_welc : column index of pumping well.
    #    attr_welp : pumping rate for "WEL" package.
    welp_low = 1
    welp_up = 100
    def randwelidx(nrow_low, nrow_up, ncol_low, ncol_up):
        r = random.randint(nrow_low,nrow_up)
        c = random.randint(ncol_low, ncol_up)
        return r,c
    #toolbox.register("attr_welindx", randwelidx, 0, nrow-1, 0, ncol-1)
    '''
    toolbox.register("attr_welindx_1", np.random.randint, 0, np.shape(welc_1)[0]-1)
    toolbox.register("attr_welindx_2", np.random.randint, 0, np.shape(welc_2)[0]-1)
    toolbox.register("attr_welindx_3", np.random.randint, 0, np.shape(welc_3)[0]-1)
    toolbox.register("attr_welindx_4", np.random.randint, 0, np.shape(welc_4)[0]-1)
    toolbox.register("attr_welindx_5", np.random.randint, 0, np.shape(welc_5)[0]-1)
    '''
    toolbox.register("attr_welp_1", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_2", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_3", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_4", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_5", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_6", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_7", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_8", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_9", np.random.randint, welp_low, welp_up)
    toolbox.register("attr_welp_10", np.random.randint, welp_low, welp_up)
    # Structure initializers: define 'individual' to be an individual
    # Consisting of 50 'attr_bool' elements ('genes')
    #toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual,
     #                (toolbox.attr_welindx_1, toolbox.attr_welindx_2, toolbox.attr_welindx_3, toolbox.attr_welindx_4, toolbox.attr_welindx_5, toolbox.attr_welp_1, toolbox.attr_welp_2, toolbox.attr_welp_3, toolbox.attr_welp_4, toolbox.attr_welp_5), 1)
    toolbox.register("individual", deap.tools.initCycle, deap.creator.Individual, (toolbox.attr_welp_1, toolbox.attr_welp_2, toolbox.attr_welp_3, toolbox.attr_welp_4, toolbox.attr_welp_5, toolbox.attr_welp_6, toolbox.attr_welp_7, toolbox.attr_welp_8, toolbox.attr_welp_9, toolbox.attr_welp_10), 1)

    # define the population to be a list of 'individual's
    toolbox.register("population", deap.tools.initRepeat, list, toolbox.individual)

    # ----------
    # Operator registration
    # ----------
    # register the goal / fitness function
    toolbox.register("evaluate", evalObjNSGA_2)

    def mutBenchmark(individual,low,up,std_welidx,indpb):
        # well location
        if random.random() < indpb:
            r,c = individual[0]
            r = r + int(random.gauss(0,std_welidx))
            c = c + int(random.gauss(0,std_welidx))
            if r < low[0][0]:
                r = low[0][0]
            elif r > up[0][1]:
                r = up[0][0]
            if c < low[0][0]:
                c = low[0][0]
            elif c > up[0][1]:
                c = up[0][1]
            individual[0] = (r,c)
        # update each pumping rate
        for i in range(1,len(individual)):
            if random.random() < indpb:
                individual[i] = random.uniform(low[i],up[i])

        return individual
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    # toolbox.register("mutate", tools.mutGaussian, indpb=0.20, mu=10, sigma=10)
    low = [welp_low, welp_low, welp_low, welp_low, welp_low, welp_low, welp_low, welp_low, welp_low, welp_low]
    up = [welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up, welp_up]
    # register the crossover operator
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, low=low, up=up, eta=0)
    #low = [(0, 0), welp_1_low, welp_2_low, welp_3_low]
    #up  = [(nrow-1, ncol-1), welp_1_up, welp_2_up, welp_3_up]
    # register a mutation operator with a probability to flip each attribute/gene of 0.05
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=0, indpb=0.1)

    # operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    # k  : number of selected individual
    # nd : non-dominated algorithm to use.
    toolbox.register("select", tools.selNSGA2, nd='standard')
    # }}}

    random.seed(0)

    # create an initial population of 50 individuals (where each individual is a list of integers)
    pop = toolbox.population(n=npop)

    print('check pop')

    print("Start of evolution")
    # Evaluate the entire population
    fitnesses1 = np.zeros((npop,))
    fitnesses2 = np.zeros((npop,))
    order = np.zeros((npop,))

    # multiprocessing
    queue = multiprocessing.Queue()
    invalid_ind = [ind for ind in pop if not ind.fitness.valid]
    proc = []
    for i, ind in enumerate(invalid_ind):
        p = threading.Thread(target=toolbox.evaluate,
                    args=(copy.deepcopy(mf), i, workdir, ind[0], ind[1], ind[2], ind[3], ind[4], ind[5], ind[6], ind[7], ind[8], ind[9], queue,))
        proc.append(p)
        p.start()

    for i, p in enumerate(proc):
        p.join()
        order[i], fitnesses1[i], fitnesses2[i] = queue.get()

    # sort results. because the job results are unordered.
    fitnesses1 = fitnesses1[np.argsort(order)]
    fitnesses2 = fitnesses2[np.argsort(order)]

    # conduct main DEAP loop {{{
    for i in range(npop):
        pop[i].fitness.values = (fitnesses1[i],fitnesses2[i])

    # no actual selection
    pop = toolbox.select(pop, len(pop))
    #offspring = tools.selTournamentDCD(pop,int(npop/4)*4)
    #for ind in offspring:
    #    print(ind.fitness.crowding_dist)

    print("  Evaluated %i individuals" % len(pop))
    g = 0
    #with open(resultsdir + 'ga_gen%03d.txt' % (g), 'w') as fid:
    #    fid.write('index,welx,wely,welp_1,welp_2,welp_3,total_conc,cost1,cost2,cost3\n')
    #    for i in range(npop):
    #        fid.write('%d,%f,%f,%f,%f,%f,%f,%f,%f,%f\n' % (i, welx[pop[i][0]], wely[pop[i][0]], pop[i][1], pop[i][2], pop[i][3], fitnesses1[i], fitnesses2[i]))
    '''
    weli1_  = np.zeros((npop,))
    weli2_  = np.zeros((npop,))
    weli3_ = np.zeros((npop,))
    weli4_ = np.zeros((npop,))
    weli5_ = np.zeros((npop,))
    welx1_  = np.zeros((npop,))
    wely1_  = np.zeros((npop,))
    welx2_  = np.zeros((npop,))
    wely2_ = np.zeros((npop,))
    welx3_ = np.zeros((npop,))
    wely3_ = np.zeros((npop,))
    welx4_ = np.zeros((npop,))
    wely4_ = np.zeros((npop,))
    welx5_ = np.zeros((npop,))
    wely5_ = np.zeros((npop,))
    '''
    welp1_ = np.zeros((npop,))
    welp2_ = np.zeros((npop,))
    welp3_ = np.zeros((npop,))
    welp4_ = np.zeros((npop,))
    welp5_ = np.zeros((npop,))
    welp6_ = np.zeros((npop,))
    welp7_ = np.zeros((npop,))
    welp8_ = np.zeros((npop,))
    welp9_ = np.zeros((npop,))
    welp10_ = np.zeros((npop,))
    #print(np.shape(xg))
    '''
    for i, ind in enumerate(pop):
        weli1_[i], weli2_[i], weli3_[i], weli4_[i], weli5_[i], welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i] = ind[:]
        welx1_[i], wely1_[i], welx2_[i], wely2_[i], welx3_[i], wely3_[i], welx4_[i], wely4_[i], welx5_[i], wely5_[i] = welx_1[weli1_[i]], wely_1[weli1_[i]], welx_2[weli2_[i]], wely_2[weli2_[i]], welx_3[weli3_[i]], wely_3[weli3_[i]], welx_4[weli4_[i]], wely_4[weli4_[i]], welx_5[weli5_[i]], wely_5[weli5_[i]]
    data = np.transpose([welx1_, wely1_, welx2_, wely2_, welx3_, wely3_, welx4_, wely4_, welx5_, wely5_, welp1_, welp2_, welp3_, welp4_, welp5_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data, columns=['welx_1', 'wely_1', 'welx_2', 'wely_2', 'welx_3', 'wely_3', 'welx_4', 'wely_4', 'welx_5', 'wely_5', 'welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5','cost1(money)', 'cost2(conc)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))
    '''
    for i, ind in enumerate(pop):
        welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
    data = np.transpose([welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_, welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
    df = pandas.DataFrame(data=data,
                          columns=['welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5', 'welp_6', 'welp_7', 'welp_8', 'welp_9', 'welp_10', 'cost1(pumping)', 'cost2(head)'])
    df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g))

    # Begin evolution
    for g in range(NGEN):  # {{{
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        #offspring = toolbox.select(pop, len(pop))
        offspring = modules.selTournamentDCD_(pop)
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover and mutation on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):

            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)

            toolbox.mutate(child1)
            toolbox.mutate(child2)
            del child1.fitness.values, child2.fitness.values
                # fitness values of the children must be recalculated later
                # del child1.fitness.values
                # del child2.fitness.values

        # for mutant in offspring:
            # mutate an individual with probability MUTPB
            # toolbox.mutate(mutant)
            # del mutant.fitness.values

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        proc = []
        for i, ind in enumerate(invalid_ind):
            #print('ind[0], ind[1], ind[2], ind[3] = %d, %f, %f, %f'%(ind[0], ind[1], ind[2], ind[3]))
            #print('welc = %d, welr = %d, welp_1 = %f, welp_2 = %f, welp_3 = %f'%(welc[ind[0]], welr[ind[0]], ind[1], ind[2], ind[3]))
            p = threading.Thread(target=toolbox.evaluate,
                                 args=(copy.deepcopy(mf), i, workdir, ind[0], ind[1], ind[2], ind[3], ind[4], ind[5], ind[6], ind[7], ind[8], ind[9], queue,))
            proc.append(p)
            p.start()

        for i, p in enumerate(proc):
            order[i], fitnesses1[i], fitnesses2[i] = queue.get()

        fitnesses1 = fitnesses1[np.argsort(order)]
        fitnesses2 = fitnesses2[np.argsort(order)]

        print('update offspring fitnessses values')
        for ind, fit1, fit2 in zip(offspring, fitnesses1, fitnesses2):
            ind.fitness.values = (fit1,fit2)

        print("Evaluated %i individuals" % len(invalid_ind))
        # The population is selected by NSGA-2
        pop = toolbox.select(pop+offspring, npop)
        print('   save results.')
        welp1_[i], welp2_[i], welp3_[i], welp4_[i], welp5_[i], welp6_[i], welp7_[i], welp8_[i], welp9_[i], welp10_[i] = ind[:]
        data = np.transpose([welp1_, welp2_, welp3_, welp4_, welp5_, welp6_, welp7_, welp8_, welp9_, welp10_, fitnesses1, fitnesses2])
        df = pandas.DataFrame(data=data, columns=['welp_1', 'welp_2', 'welp_3', 'welp_4', 'welp_5', 'welp_6', 'welp_7', 'welp_8', 'welp_9', 'welp_10', 'cost1(money)', 'cost2(conc)'])
        df.to_csv(resultsdir + 'ga_gen%03d.csv' % (g+1))
        # }}}

    print("-- End of (successful) evolution --")

    # show elapsed time.
    time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
#}}}
if perform(org, 'Plot figure'):
    namemf = 'mf'
    model_ws_1 = './Noseong/GA2'
    model_ws_2 = './Noseong/GA3'
    # Load model
    mf = flopy.modflow.Modflow.load(namemf + '.nam', version='mfnwt', exe_name='mfnwt', model_ws=model_ws_2)
    data_1 = flopy.utils.binaryfile.HeadFile(model_ws_2+'/mf.hed')
    #data_2 = flopy.utils.binaryfile.UcnFile(model_ws_1+'/MT3D002.UCN')
    #times = data.get_times()
    # Plot multi-component transport model result -> Time step is 200 days
    os.chdir('./Noseong')
    #conc_1  = data_1.get_data(totim=1740.0, mflay=0)
    #conc_2  = data_2.get_data(totim=1740.0, mflay=0)
    conc_3  = data_1.get_data(totim=243.0, mflay=0)
    #conc_9  = data_3.get_data(totim=1500.0, mflay=0)
    # Plot and save png file
    #plotFlopy3d(mf, conc_1, title='TCE(test)', fontsize=15, colorbartitle='TCE (mg/L)', caxis=[0, 1])
    #plotFlopy3d(mf, conc_3, title='TCE(minimum)_200 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_5, title='TCE(minimum)_400 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_6, title='TCE(minimum)_600 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_7, title='TCE(minimum)_800 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    plotFlopy3d(mf, conc_3, title='Pumping_max', fontsize=20, colorbartitle='Head (m)', caxis=[0, 40])
    #plotFlopy3d(mf, conc_3, title='TCE(maximum)_scenario_1_final', fontsize=22, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel("x(m)", labelpad=12, size=18)
    plt.ylabel("y(m)", labelpad=12, size=18)
    #plt.savefig('TCE(minimum)_200 days', dpi=1000)
    #plt.savefig('TCE(minimum)_400 days', dpi=1000)
    #plt.savefig('TCE(minimum)_600 days', dpi=1000)
    #plt.savefig('TCE(minimum)_800 days', dpi=1000)
    #plt.savefig('TCE(minimum)_final', dpi=1000)
    #plt.savefig('TCE(maximum)_scenario_1_final', dpi=1000)
    plt.show()
#}}}
if perform(org, 'Run model'):
    model_ws = './Noseong/GA2'
    mf = flopy.modflow.Modflow('mf', exe_name='mfnwt', model_ws=model_ws)
    success, buff = mf.run_model()
#}}}
if perform(org, 'Plot figure'):
    model_ws_2 = './Stochastic_S1/010/'
    mf = flopy.modflow.Modflow.load('./GA34/mf.nam', version='mf2005', exe_name='mf2005', model_ws=model_ws_2)
    data = flopy.utils.binaryfile.UcnFile('./010/MT3D001.UCN')
    #data_2 = flopy.utils.binaryfile.UcnFile(model_ws_1+'/MT3D002.UCN')
    #times = data.get_times()
    # Plot multi-component transport model result -> Time step is 200 days
    os.chdir('./010')
    conc_1  = data.get_data(totim=300.0, mflay=0)
    conc_2  = data.get_data(totim=600.0, mflay=0)
    conc_3  = data.get_data(totim=900.0, mflay=0)
    conc_4  = data.get_data(totim=1200.0, mflay=0)
    conc_5  = data.get_data(totim=1740.0, mflay=0)
    #conc_9  = data_3.get_data(totim=1500.0, mflay=0)
    # Plot and save png file
    #plotFlopy3d(mf, conc_1, title='TCE(test)', fontsize=15, colorbartitle='TCE (mg/L)', caxis=[0, 1])
    #plotFlopy3d(mf, conc_3, title='TCE(minimum)_200 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_5, title='TCE(minimum)_400 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_6, title='TCE(minimum)_600 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_7, title='TCE(minimum)_800 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    plotFlopy3d(mf, conc_5, title='TCE_Final', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_3, title='TCE(maximum)_scenario_1_final', fontsize=22, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel("x(m)", labelpad=12, size=18)
    plt.ylabel("y(m)", labelpad=12, size=18)
    #plt.savefig('TCE(minimum)_200 days', dpi=1000)
    #plt.savefig('TCE(minimum)_400 days', dpi=1000)
    #plt.savefig('TCE(minimum)_600 days', dpi=1000)
    #plt.savefig('TCE(minimum)_800 days', dpi=1000)
    #plt.savefig('TCE(minimum)_final', dpi=1000)
    plt.savefig('TCE(uncertainty)_Final', dpi=600)
    plt.show()
#}}}
if perform(org, 'PNG to GIF'):
    # Create the frames
    frames = []
    imgs = glob.glob('./010/sequence/*.png')
    for i in imgs:
        new_frame = Image.open(i)
        frames.append(new_frame)
    # Change the filepath for GIF
    # Save into a GIF file that loops forever
    frames[0].save('TCE_uncertainty_new.gif', format='GIF',
                   append_images=frames[1:],
                   save_all=True,
                   duration=300, loop=0)
#}}}
if perform(org, 'Optimization with Remedial action at WIC'):
    namemf = 'mf'
    namemt3d = 'mt'
    mf_ws = './Remedial_action_3/mf_MODFLOW_text/'
    mt_ws = './Remedial_action_3/mt_MT3D'

    # set working directory
    workdir = './Remedial_action_3/'
    resultsdir = workdir + '/Results/'
#}}}
if perform(org, 'Plot Pareto optimal front'):
    def pareto_frontier(Xs, Ys, maxX=True, maxY=True):
        # Sort the list in either ascending or descending order of X
        myList = sorted([[Xs[i], Ys[i]] for i in range(len(Xs))], reverse=maxX)
        # Start the Pareto frontier with the first value in the sorted list
        p_front = [myList[0]]
        # Loop through the sorted list
        for pair in myList[1:]:
            if maxY:
                if pair[1] >= p_front[-1][1]:  # Look for higher values of Y…
                    p_front.append(pair)  # … and add them to the Pareto frontier
            else:
                if pair[1] <= p_front[-1][1]:  # Look for lower values of Y…
                    p_front.append(pair)  # … and add them to the Pareto frontier
        # Turn resulting pairs back into a list of Xs and Ys
        p_frontX = [pair[0] for pair in p_front]
        p_frontY = [pair[1] for pair in p_front]
        return p_frontX, p_frontY

    df = pandas.read_csv('./Remedial_action_5/Results/ga_gen100.csv')

    Xs = df['cost1(money)']
    Ys = df['cost2(conc)']
    # Find lowest values for cost and highest for savings
    p_front = pareto_frontier(Xs, Ys, maxX=False, maxY=False)
    # Plot a scatter graph of all results
    plt.scatter(Xs, Ys)
    plt.title('Pareto optimal front', pad=10, fontdict={'family': 'Times New Roman',
                                                        'color': 'black',
                                                        'weight': 'bold',
                                                        'size': 20})
    plt.xlabel('Cost (KRW)', labelpad=10, fontdict={'family': 'Times New Roman',
                                                   'color': 'black',
                                                   'weight': 'bold',
                                                   'size': 16})
    plt.ylabel('Concentration (mg/L)', labelpad=10, fontdict={'family': 'Times New Roman',
                                                              'color': 'black',
                                                              'weight': 'bold',
                                                              'size': 16})
    plt.xticks(size=16, linespacing=1.0, color='black')
    plt.yticks(size=16, linespacing=1.0, color='black')
    # Then plot the Pareto frontier on top
    #plt.plot(p_front[0], p_front[1])
    #print(p_front[0], p_front[1])
    p1 = np.reshape(p_front[0], (42,1))
    p2 = np.reshape(p_front[1], (42,1))
    plt.figure(2)
    plt.scatter(p1, p2)
    plt.title('Pareto optimal front', pad=10, fontdict={'family': 'Times New Roman',
                        'color': 'black',
                        'weight': 'bold',
                        'size': 20})
    plt.xlabel('Cost(KRW)', labelpad=10, fontdict= {'family' : 'Times New Roman',
                        'color': 'black',
                        'weight': 'bold',
                        'size': 16})
    plt.ylabel('Concentration (mg/L)', labelpad=10, fontdict= {'family' : 'Times New Roman',
                        'color': 'black',
                        'weight': 'bold',
                        'size': 16})
    plt.xticks(size=16, linespacing=1.0, color = 'black')
    plt.yticks(size=16, linespacing=1.0, color = 'black')

    #plt.plot(p1, p2)
    print(p1)
    print(p2)
    #plt.savefig('Pareto optimal front')
    plt.show()
#}}}
if perform(org, 'Plot figure'):
    m = flopy.modflow.Modflow()
    namemf = './Remedial_action_3/mf_MODFLOW_text/new_w_13yrs_new'
    namemt3d = 'new_w_13yrs_new'
    model_ws_1 = './Remedial_action_3/mf_MODFLOW_text'
    model_ws_2 = './Remedial_action_3/mt_MT3D'
    # Load LPF package
    mf = flopy.modflow.ModflowLpf.load(namemf + '.lpf', model=m)
    '''
    data_1 = flopy.utils.binaryfile.UcnFile(model_ws_2+'/MT3D001.UCN')
    #data_2 = flopy.utils.binaryfile.UcnFile(model_ws_1+'/MT3D002.UCN')
    #times = data.get_times()
    # Plot multi-component transport model result -> Time step is 200 days
    obs = pandas.read_excel('./Remedial_action_3/Observation_well.xlsx')
    # Load observation well
    print(obs)
    #Set x, y origin
    fdg.Grid.xoffset = 282596.395
    fdg.Grid.yoffset = 530866.16
    welr, welc = flopyUtils.xy2index(mf, obs['X'], obs['Y'])
    welname = obs['Name'].values
    head_obs = obs.iloc[:, -1]
    os.chdir('./Remedial_action_3')
    conc_1 = data_1.get_data(totim=1140.0, mflay=0) #2012
    conc_2 = data_1.get_data(totim=1500.0, mflay=0) #2013
    conc_3 = data_1.get_data(totim=1860.0, mflay=0) #2014
    conc_4 = data_1.get_data(totim=2220.0, mflay=0) #2015
    #conc_9  = data_3.get_data(totim=1500.0, mflay=0)
    # Plot and save png file
    #plotFlopy3d(mf, conc_1, title='TCE(test)', fontsize=15, colorbartitle='TCE (mg/L)', caxis=[0, 1])
    #plotFlopy3d(mf, conc_3, title='TCE(minimum)_200 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_5, title='TCE(minimum)_400 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_6, title='TCE(minimum)_600 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    #plotFlopy3d(mf, conc_7, title='TCE(minimum)_800 days', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 3])
    fig, ax = plt.subplots()
    #im = data_1.plot(axes=ax, mflay=0, colorbar = 'TCE (mg/L)', cmap='jet', clabel='TCE (mg/L)',masked_values=[-999],vmin=0,vmax=1)
    #plotFlopy3d(mf, conc_4, title='TCE_2015', fontsize=20, colorbartitle='TCE (mg/L)', caxis=[0, 1])
    ax.scatter(obs['X'].values, obs['Y'].values, 10, marker='^',color='g',label='obs.',edgecolor='k')
    ax.legend()
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    plotFlopy3d(mf, conc_3, title='TCE(2015', fontsize=22, colorbartitle='TCE (mg/L)', caxis=[0, 1])
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel("x(m)", labelpad=12, size=18)
    plt.ylabel("y(m)", labelpad=12, size=18)
    #plt.savefig('TCE(minimum)_200 days', dpi=1000)
    #plt.savefig('TCE(minimum)_400 days', dpi=1000)
    #plt.savefig('TCE(minimum)_600 days', dpi=1000)
    #plt.savefig('TCE(minimum)_800 days', dpi=1000)
    #plt.savefig('TCE(minimum)_final', dpi=1000)
    #plt.savefig('TCE_2015', dpi=600)
    plt.show()
    '''
#}}}
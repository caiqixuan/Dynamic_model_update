'''
将静态模型的组件替换为动态组件
'''
import copy
import re
import torch
from torch import nn

from My_dy_op import *


def make_divisible(v, divisor=1, min_value=None):
    """使通道数可被 divisor 整除，用于动态通道列表中各档位的对齐"""
    min_value = 0
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def change_component(model, pre_name, x, in_x, name_list, channel_gate_num, layer_name=None, static_component_list=[],
                     zero_start=False):
    """
    将单个网络层替换为动态版本（DS 系列组件）
    通过字符串构造并 exec 执行赋值语句，实现模型原位修改
    支持数值索引 ([%d]) 和属性名索引 (.%s) 两种路径格式
    """
    t1 = ".%s"
    t2 = "[%d]"
    tmp_str = copy.deepcopy(pre_name)
    tmp_command = copy.deepcopy(name_list)
    in_x = Get_channel_num(x, in_x)
    change_command = Get_layer_setting(x, in_x, channel_gate_num, static_list=static_component_list,
                                       zero_start=zero_start)
    if change_command is not None:
        try:
            exec(str(int(layer_name)))
            tmp_str += t2
            if layer_name is not None:
                tmp_command.append(int(layer_name))
            if (tmp_str % tuple(tmp_command)).replace(" ", "") in static_component_list:
                return
            tmp_str += '= %s'
            tmp_command.append(Get_layer_setting(x, in_x, channel_gate_num, zero_start=zero_start))
            tmp_str = tmp_str.replace(" ", "")
            exec(tmp_str % tuple(tmp_command))
        except:
            tmp_str += t1
            if layer_name is not None:
                tmp_command.append(layer_name)
            if (tmp_str % tuple(tmp_command)).replace(" ", "") in static_component_list:
                return
            tmp_str += '= %s'
            tmp_command.append(Get_layer_setting(x, in_x, channel_gate_num, zero_start=zero_start))
            tmp_str = tmp_str.replace(" ", "")
            exec(tmp_str % tuple(tmp_command))


def replace_model_component(root_model, now_model, channel_gate_num=8, in_x=0, name_list=[], pre_name='model',
                            static_component_list=[], zero_start=False, none_skip_list=[]):
    """递归遍历模型树，将叶子层（无子模块）替换为动态组件"""
    for name, x in now_model.named_children():
        if len(list(x.children())) == 0:
            change_component(model=root_model, pre_name=pre_name, layer_name=name,
                             x=x, in_x=in_x, name_list=name_list,
                             channel_gate_num=channel_gate_num,
                             static_component_list=static_component_list, zero_start=zero_start)
        else:
            t1 = ".%s "
            t2 = "[%d]"
            try:
                exec(str(int(name)))
                tmp = copy.deepcopy(pre_name)
                tmp += t2
                tname_list = copy.deepcopy(name_list)
                tname_list.append(int(name))
                module_name = tmp % tuple(tname_list)
                module_name = module_name.replace(' ', '')
                if module_name in none_skip_list:
                    replace_model_component(root_model=root_model, now_model=x, in_x=in_x,
                                            channel_gate_num=channel_gate_num,
                                            pre_name=tmp, name_list=tname_list,
                                            static_component_list=static_component_list,
                                            zero_start=False, none_skip_list=none_skip_list)
                else:
                    replace_model_component(root_model=root_model, now_model=x, in_x=in_x,
                                            channel_gate_num=channel_gate_num,
                                            pre_name=tmp, name_list=tname_list,
                                            static_component_list=static_component_list,
                                            zero_start=zero_start, none_skip_list=none_skip_list)
            except:
                tmp = copy.deepcopy(pre_name)
                tmp += t1
                tname_list = copy.deepcopy(name_list)
                tname_list.append(name)
                module_name = tmp % tuple(tname_list)
                module_name = module_name.replace(' ', '')
                if module_name in none_skip_list:
                    replace_model_component(root_model=root_model, now_model=x, in_x=in_x,
                                            channel_gate_num=channel_gate_num,
                                            pre_name=tmp, name_list=tname_list,
                                            static_component_list=static_component_list,
                                            zero_start=False, none_skip_list=none_skip_list)
                else:
                    replace_model_component(root_model=root_model, now_model=x, in_x=in_x,
                                            channel_gate_num=channel_gate_num,
                                            pre_name=tmp, name_list=tname_list,
                                            static_component_list=static_component_list,
                                            zero_start=zero_start, none_skip_list=none_skip_list)


def model_to_dynamic(root_model, now_model, channel_gate_num=8, in_x=0, pre_name='model',
                     static_component_list=[], zero_start=True, none_skip_list=[]):
    """主入口：将整个静态模型递归替换为动态组件，返回修改后的模型"""
    name_list = []
    replace_model_component(root_model, now_model, channel_gate_num=channel_gate_num,
                            in_x=in_x, name_list=name_list, pre_name=pre_name,
                            static_component_list=static_component_list,
                            zero_start=zero_start, none_skip_list=none_skip_list)
    return root_model


def Get_channel_num(ori_layer, in_x):
    """通过字符串解析获取卷积层或线性层的输入通道数，非 Conv/Linear 层直接返回 in_x"""
    if 'DS' in str(ori_layer):
        return 0
    if 'Conv' in str(ori_layer):
        in_m = re.search("\(.*\)", str(ori_layer)).group()[1:-1]
        re_list = in_m.split(',')
        return int(re_list[1])
    elif 'Linear' in str(ori_layer):
        in_m = re.search("\(.*\)", str(ori_layer)).group()[1:-1]
        in_m = in_m.replace(' ', '')
        re_list = in_m.split(',')
        return int(re_list[1][13:])
    else:
        return in_x


def Get_groups(ori_layer):
    """通过字符串解析获取卷积层的 groups 参数，未指定则返回 1"""
    if 'DS' in str(ori_layer):
        return 1
    if 'Conv' in str(ori_layer):
        in_m = re.search("\(.*\)", str(ori_layer)).group()[1:-1]
        re_list = in_m.split(',')
        for x in re_list:
            if 'groups' in x:
                return int(x[8:])
    return 1


def Get_layer_setting(ori_layer, channel_in, channel_gate_num=4, static_list=None, zero_start=True):
    """
    解析层的字符串表示，生成对应动态版本（DS 系列）的构造代码字符串
    支持 Conv / BatchNorm / Linear / Pool 四种层类型
    返回形如 "DSConv2d(in_channels_list=[...], out_channels_list=[...], ...)" 的字符串
    """
    st = 0 if zero_start else 1
    in_m = re.search("\(.*\)", str(ori_layer)).group()[1:-1]
    re_list = in_m.split(',')
    conv_dic = {}
    change_str = None
    if static_list is not None:
        if str(ori_layer)[:(len(str(ori_layer)) - len(in_m) - 2)] in static_list:
            return None
    if str(ori_layer)[:2] == 'DS':
        return None
    if 'Conv' in str(ori_layer):
        groups_num = 1
        for x in re_list:
            if 'groups' in x:
                groups_num = int(x[8:])
                break
        conv_dic['in_channels_list'] = [
            make_divisible(i / (channel_gate_num + st) * int(re_list[0]), divisor=groups_num) for i in
            range(st, channel_gate_num + 1 + st)]
        conv_dic['out_channels_list'] = [
            make_divisible(i / (channel_gate_num + st) * int(re_list[1]), divisor=groups_num) for i in
            range(st, channel_gate_num + 1 + st)]
        t = re_list[2]
        for i in range(3, len(re_list)):
            t += ',' + re_list[i]
        temp = 'DS' + str(ori_layer).split('(')[0]
        change_str = '%s(in_channels_list=%s,out_channels_list=%s,%s)' % (
            temp, conv_dic['in_channels_list'], conv_dic['out_channels_list'], t)

    elif 'BatchNorm' in str(ori_layer):
        conv_dic['num_features_list'] = [make_divisible(i / (channel_gate_num + st) * int(re_list[0])) for i in
                                         range(st, channel_gate_num + 1 + st)]
        t = re_list[1]
        for i in range(2, len(re_list)):
            t += ',' + re_list[i]
        temp = 'DS' + str(ori_layer).split('(')[0]
        change_str = '%s(num_features_list=%s,%s)' % (temp, conv_dic['num_features_list'], t)

    elif 'Linear' in str(ori_layer):
        conv_dic['in_features_list'] = [make_divisible(i / (channel_gate_num + st) * int(re_list[0][12:])) for i in
                                        range(st, channel_gate_num + 1 + st)]
        conv_dic['out_features_list'] = [make_divisible(i / (channel_gate_num + st) * int(re_list[1][14:])) for i in
                                         range(st, channel_gate_num + 1 + st)]
        t = re_list[2]
        for i in range(3, len(re_list)):
            t += ',' + re_list[i]
        temp = 'DS' + str(ori_layer).split('(')[0]
        change_str = '%s(in_features_list=%s,out_features_list=%s,%s)' % (
            temp, conv_dic['in_features_list'], conv_dic['out_features_list'], t)

    elif 'Pool' in str(ori_layer):
        conv_dic['channel_list'] = [make_divisible(i / (channel_gate_num + st) * channel_in) for i in
                                    range(st, channel_gate_num + 1 + st)]
        t = re_list[0]
        for i in range(1, len(re_list)):
            t += ',' + re_list[i]
        temp = 'DS' + str(ori_layer).split('(')[0]
        if hasattr(ori_layer, "return_indices"):
            change_str = '%s(channel_list=%s,%s,return_indices = True)' % (temp, conv_dic['channel_list'], t)
        else:
            change_str = '%s(channel_list=%s,%s)' % (temp, conv_dic['channel_list'], t)
    return change_str


def set_ins_outs_static(model, ins_static_list, outs_static_list):
    """将指定模块的输入/输出通道设为静态（冻结不可变），通过 exec 动态设置属性"""
    tin = ".in_chn_static = True"
    tout = ".out_chn_static = True"
    for x in ins_static_list:
        exec(x.replace(" ", "") + tin)
    for x in outs_static_list:
        exec(x.replace(" ", "") + tout)


if __name__ == '__main__':
    from torchvision.models import resnet50

    model = resnet50(pretrained=False)
    model_to_dynamic(root_model=model, now_model=model)
    print(model)

from graphviz import Digraph

def draw_architecture():
    # 创建有向图，设置为从上到下布局，正交线条风格（更像电路图/架构图）
    dot = Digraph('YOLO_RT_DETR_Custom', comment='Network Architecture')
    dot.attr(rankdir='TB', splines='ortho', nodesep='0.6', ranksep='0.8')
    
    # 全局节点样式：Helvetica字体，矩形，填充颜色
    dot.attr('node', shape='box', style='rounded,filled', fontname='Helvetica', fontsize='10', height='0.4')
    dot.attr('edge', fontname='Helvetica', fontsize='8', color='#555555')

    # 定义颜色方案 (学术风)
    c_backbone = '#E1F5FE'  # 浅蓝
    c_neck = '#FFF3E0'      # 浅橙
    c_head = '#E8F5E9'      # 浅绿
    c_module = '#FFCCBC'    # 重点模块高亮 (深橙)
    c_op = '#F5F5F5'        # 普通操作 (灰色)
    c_trans = '#D1C4E9'     # Transformer相关 (浅紫)

    # --- Backbone ---
    with dot.subgraph(name='cluster_0') as c:
        c.attr(label='Backbone (Feature Extraction)', style='dashed', color='gray')
        c.node('P1', 'Conv (P1/2)\n64ch', fillcolor=c_backbone)
        c.node('P2', 'Conv (P2/4)\n128ch', fillcolor=c_backbone)
        c.node('L2', 'C2f\n128ch', fillcolor=c_backbone)
        c.node('P3', 'Conv (P3/8)\n256ch', fillcolor=c_backbone)
        c.node('L4', 'C2f_LGLB_Eff (P3)\n256ch', fillcolor=c_module, penwidth='2.0') # 创新点
        c.node('P4', 'Conv (P4/16)\n384ch', fillcolor=c_backbone)
        c.node('L6', 'C2f_LGLB_Eff (P4)\n384ch', fillcolor=c_module, penwidth='2.0') # 创新点
        c.node('P5', 'Conv (P5/32)\n384ch', fillcolor=c_backbone)
        c.node('L8', 'C2f_LGLB_Eff (P5)\n384ch', fillcolor=c_module, penwidth='2.0') # 创新点

        # Backbone 连接
        c.edge('P1', 'P2')
        c.edge('P2', 'L2')
        c.edge('L2', 'P3')
        c.edge('P3', 'L4')
        c.edge('L4', 'P4')
        c.edge('P4', 'L6')
        c.edge('L6', 'P5')
        c.edge('P5', 'L8')

    # --- Neck / Hybrid Encoder ---
    with dot.subgraph(name='cluster_1') as c:
        c.attr(label='Neck (Hybrid Encoder & Fusion)', style='dashed', color='gray')
        
        # Top-Down Stream 1 (Processing P5)
        c.node('L9', 'Proj Conv\n256ch', fillcolor=c_op)
        c.node('L10', 'Transformer Encoder\nMSLA Simplified\n1024ch', fillcolor=c_trans, shape='component', penwidth='2.0') # 核心创新
        c.node('L11', 'Conv (Y5)\n256ch', fillcolor=c_neck)
        
        # P5 -> P4 Fusion
        c.node('Upsample1', 'Upsample (2x)', fillcolor=c_op, shape='oval')
        c.node('L13', 'Proj Conv (P4)', fillcolor=c_op)
        c.node('Concat1', 'Concat', shape='diamond', style='filled', fillcolor='white', height='0.3')
        c.node('L15', 'RepC3 (P4_Fused)\n256ch', fillcolor=c_neck)
        c.node('L16', 'Conv (Y4)\n128ch', fillcolor=c_neck)

        # P4 -> P3 Fusion (Multi-input)
        c.node('Upsample2', 'Upsample (2x)', fillcolor=c_op, shape='oval')
        c.node('L18', 'SPDDWConv (P2)\nSpace-to-Depth', fillcolor=c_module, penwidth='2.0') # 创新点
        c.node('Concat2', 'Concat (P2+P3+P4)', shape='diamond', style='filled', fillcolor='white', height='0.3')
        c.node('L20', 'CSPOmniKernel\nFeature Fusion', fillcolor=c_module, shape='octagon', penwidth='2.0') # 创新点
        c.node('L21', 'RepC3 (P3_Fused)\n256ch', fillcolor=c_neck)

        # Bottom-Up Stream (P3 -> P4 -> P5)
        # P3 -> P4
        c.node('L22', 'Conv (Down)', fillcolor=c_op)
        c.node('Concat3', 'Concat', shape='diamond', style='filled', fillcolor='white')
        c.node('L24', 'RepC3 (P4_Out)\n256ch', fillcolor=c_neck)

        # P4 -> P5
        c.node('L25', 'Conv (Down)', fillcolor=c_op)
        c.node('Concat4', 'Concat', shape='diamond', style='filled', fillcolor='white')
        c.node('L27', 'RepC3 (P5_Out)\n256ch', fillcolor=c_neck)

    # --- Head ---
    with dot.subgraph(name='cluster_2') as c:
        c.attr(label='Head (Detection)', style='dashed', color='gray')
        c.node('Decoder', 'RT-DETR Decoder\n(Query Selection & Transformer)', shape='Mrecord', style='filled', fillcolor=c_head, height='0.8')
        c.node('Output', 'Outputs\n(Box, Class)', shape='plaintext')

    # --- Cross-Layer Connections (Edges) ---
    
    # MSLA Flow
    dot.edge('L8', 'L9')
    dot.edge('L9', 'L10')
    dot.edge('L10', 'L11')
    
    # First Fusion (P5+P4)
    dot.edge('L11', 'Upsample1')
    dot.edge('Upsample1', 'Concat1')
    dot.edge('L6', 'L13') # From P4 backbone
    dot.edge('L13', 'Concat1')
    dot.edge('Concat1', 'L15')
    dot.edge('L15', 'L16')

    # Second Fusion (Complex: P2+P3+P4)
    dot.edge('L16', 'Upsample2')
    dot.edge('Upsample2', 'Concat2')
    
    # P2 SPDDWConv Connection (From L2 in backbone)
    dot.edge('P2', 'L18', constraint='false', color='#777777', style='dashed', label='P2 Low-level')
    dot.edge('L18', 'Concat2')
    
    # P3 Connection (From L4 in backbone)
    dot.edge('L4', 'Concat2', color='#777777', label='P3')
    
    dot.edge('Concat2', 'L20')
    dot.edge('L20', 'L21')

    # PANet Bottom-Up
    dot.edge('L21', 'L22') # P3 out downsample
    dot.edge('L22', 'Concat3')
    dot.edge('L15', 'Concat3', constraint='false', color='#999999', label='Skip') # Skip from previous RepC3
    dot.edge('Concat3', 'L24')

    dot.edge('L24', 'L25')
    dot.edge('L25', 'Concat4')
    dot.edge('L10', 'Concat4', constraint='false', color='#999999', label='Skip (Transformer)') # Skip from MSLA
    dot.edge('Concat4', 'L27')

    # To Head
    dot.edge('L20', 'Decoder', label='P3')
    dot.edge('L24', 'Decoder', label='P4')
    dot.edge('L27', 'Decoder', label='P5')
    dot.edge('Decoder', 'Output')

    # Render
    dot.format = 'png' # Also supports 'pdf' for latex
    # dot.render('yolo_rtdetr_architecture', view=False) # Uncomment to save file locally
    
    return dot

# Generate the dot source code
dot = draw_architecture()
print(dot.source)
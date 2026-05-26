# 文件: 3.py
# 功能: IEEE 33节点配电网碳势监测系统

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import importlib.util
from pathlib import Path

# ===================== 页面配置 =====================
st.set_page_config(
    page_title="IEEE 33节点碳势监测系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===================== 样式定义 =====================
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: bold;
        color: #1a5276;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #e3f2fd, #bbdefb);
        border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .section-header {
        font-size: 1.4rem;
        color: #2c3e50;
        padding: 0.8rem;
        background-color: #f8f9fa;
        border-left: 5px solid #3498db;
        border-radius: 5px;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-box {
        background: white;
        padding: 1.2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        border: 1px solid #e0e0e0;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #7f8c8d;
        margin-bottom: 0.5rem;
    }
    .st-emotion-cache-1jicfl2 {
        padding-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ===================== 数据准备模块 =====================
def generate_sample_carbon_data(hours=24, num_nodes=10):
    """
    生成模拟碳势数据（单位：kgCO2/kWh）
    实际应用中可替换为OpenDSS计算结果
    """
    np.random.seed(42)  # 固定随机种子，保证可重复性

    # 创建时间序列
    base_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    time_series = [base_time + timedelta(hours=i) for i in range(hours)]

    # 初始化DataFrame
    df = pd.DataFrame({'time': time_series})
    df['hour'] = df['time'].dt.hour

    # 生成每个节点的碳势数据
    for i in range(num_nodes):
        # 基础碳势水平
        base_carbon = np.random.uniform(0.5, 1.2)  # 0.5-1.2 kgCO2/kWh

        # 时间模式：模拟日间光伏降低碳势
        time_pattern = 0.3 * np.sin(2 * np.pi * df['hour'] / 24 - np.pi / 2) + 1

        # 节点间的相关性差异
        node_shift = 0.1 * np.sin(i * np.pi / 10)

        # 添加随机波动
        noise = np.random.normal(0, 0.05, hours)

        # 合成碳势曲线
        carbon_values = base_carbon * time_pattern + node_shift + noise

        # 确保在合理范围内
        carbon_values = np.clip(carbon_values, 0.3, 1.5)

        df[f'node_{i}'] = carbon_values

    return df


# ===================== 图表绘制模块 =====================
def plot_2d_timeseries(df, selected_nodes):
    """绘制二维碳势时序图"""
    if not selected_nodes or df.empty:
        return go.Figure()

    # 准备数据
    plot_data = []
    for node in selected_nodes:
        if node in df.columns:
            temp = df[['hour', node]].copy()
            temp.columns = ['hour', 'carbon']
            temp['node'] = node
            plot_data.append(temp)

    if not plot_data:
        return go.Figure()

    plot_df = pd.concat(plot_data, ignore_index=True)

    # 创建折线图
    fig = px.line(
        plot_df,
        x='hour',
        y='carbon',
        color='node',
        labels={'hour': '时间 (小时)', 'carbon': '碳势 (kgCO₂/kWh)', 'node': '节点'},
        title='二维碳势时序变化'
    )

    fig.update_layout(
        height=450,
        hovermode='x unified',
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1
        ),
        plot_bgcolor='white',
        xaxis=dict(
            showgrid=True,
            gridwidth=0.5,
            gridcolor='#f0f0f0',
            dtick=2
        ),
        yaxis=dict(
            showgrid=True,
            gridwidth=0.5,
            gridcolor='#f0f0f0',
            range=[0, max(1.5, plot_df['carbon'].max() * 1.1)]
        )
    )

    return fig


def plot_3d_line_chart(df, selected_nodes):
    """绘制三维碳势折线图 - 已按参考图调整坐标"""
    if not selected_nodes or df.empty:
        return go.Figure()

    # 准备数据
    plot_data = []
    for node in selected_nodes:
        if node in df.columns:
            temp = df[['hour', node]].copy()
            temp.columns = ['hour', 'carbon']
            temp['node'] = node
            temp['node_idx'] = int(node.split('_')[1])
            plot_data.append(temp)

    if not plot_data:
        return go.Figure()

    plot_df = pd.concat(plot_data, ignore_index=True)

    # 创建3D折线图
    fig = go.Figure()

    colors = px.colors.qualitative.Plotly

    for i, node in enumerate(selected_nodes):
        if node not in df.columns:
            continue

        sub_df = plot_df[plot_df['node'] == node]

        fig.add_trace(go.Scatter3d(
            x=sub_df['hour'],  # 时间 (小时)
            y=sub_df['node_idx'],  # 节点编号
            z=sub_df['carbon'],  # 碳势值
            mode='lines',
            line=dict(
                width=3.5,
                color=colors[i % len(colors)]
            ),
            name=node,
            hovertemplate=(
                f"节点: {node}<br>"
                "时间: %{x} h<br>"
                "碳势: %{z:.3f} kgCO₂/kWh<br>"
                "<extra></extra>"
            )
        ))

    # 关键配置：按参考图调整坐标轴
    fig.update_layout(
        title_text='三维碳势时序变化',
        title_x=0.5,
        title_font=dict(size=20),
        scene=dict(
            xaxis=dict(
                title='时间/h',
                title_font=dict(size=14),
                tickfont=dict(size=12),
                tickvals=list(range(0, 25, 2)),
                gridcolor='lightgray',
                showbackground=True,
                backgroundcolor='white',
                showline=True,
                linecolor='gray',
                linewidth=1
            ),
            yaxis=dict(
                title='节点',
                title_font=dict(size=14),
                tickfont=dict(size=12),
                tickvals=list(range(0, 33, 5)),
                ticktext=[f'{i}' for i in range(0, 33, 5)],
                gridcolor='lightgray',
                showbackground=True,
                backgroundcolor='white',
                showline=True,
                linecolor='gray',
                linewidth=1
            ),
            zaxis=dict(
                title='EF(kgCO₂/kWh)',
                title_font=dict(size=14),
                tickfont=dict(size=12),
                tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4],
                gridcolor='lightgray',
                showbackground=True,
                backgroundcolor='white',
                showline=True,
                linecolor='gray',
                linewidth=1
            ),
            camera=dict(
                eye=dict(x=1.8, y=1.8, z=1.2),  # 俯视视角
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0)
            ),
            aspectmode='manual',
            aspectratio=dict(x=1.5, y=1, z=0.8)  # 调整轴比例
        ),
        height=600,
        margin=dict(l=0, r=0, t=50, b=0),
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='gray',
            borderwidth=1
        )
    )

    return fig


def plot_3d_surface_chart(df, selected_nodes):
    """绘制三维碳势曲面图"""
    if not selected_nodes or df.empty:
        return go.Figure()

    # 只取前几个节点显示，避免曲面过于密集
    display_nodes = selected_nodes[:8]

    # 准备矩阵数据
    hours = df['hour'].values
    node_indices = [int(node.split('_')[1]) for node in display_nodes]

    # 创建碳势矩阵
    carbon_matrix = np.zeros((len(node_indices), len(hours)))

    for i, node in enumerate(display_nodes):
        if node in df.columns:
            carbon_matrix[i, :] = df[node].values

    # 创建网格
    X, Y = np.meshgrid(hours, node_indices)

    # 创建3D曲面图
    fig = go.Figure(data=[
        go.Surface(
            x=X,
            y=Y,
            z=carbon_matrix,
            colorscale='Viridis',
            colorbar=dict(
                title='碳势 (kgCO₂/kWh)',
                thickness=20,
                len=0.7,
                tickfont=dict(size=10)
            ),
            contours=dict(
                z=dict(
                    show=True,
                    usecolormap=True,
                    project=dict(z=True)
                )
            ),
            hovertemplate=(
                "时间: %{x} h<br>"
                "节点: %{y}<br>"
                "碳势: %{z:.3f} kgCO₂/kWh<br>"
                "<extra></extra>"
            )
        )
    ])

    fig.update_layout(
        title_text='三维碳势曲面分布',
        title_x=0.5,
        title_font=dict(size=20),
        scene=dict(
            xaxis=dict(
                title='时间/h',
                title_font=dict(size=14),
                tickvals=list(range(0, 25, 4))
            ),
            yaxis=dict(
                title='节点',
                title_font=dict(size=14),
                tickvals=node_indices[::2]
            ),
            zaxis=dict(
                title='EF(kgCO₂/kWh)',
                title_font=dict(size=14)
            ),
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2)
            )
        ),
        height=600,
        margin=dict(l=0, r=0, t=50, b=0)
    )

    return fig


def plot_spatial_heatmap(df, selected_nodes):
    """绘制空间碳势分布热力图"""
    if not selected_nodes or df.empty:
        return go.Figure()

    # 生成IEEE 33节点简化布局
    def generate_layout():
        layout = {}
        # 主线坐标
        for i in range(18):
            layout[f'node_{i}'] = (i, 0)
        # 支线坐标
        for i in range(18, 33):
            layout[f'node_{i}'] = (i - 17, 1.5)
        return layout

    layout = generate_layout()

    # 获取当前时刻碳势值
    current_values = []
    node_labels = []
    positions_x = []
    positions_y = []

    for node in selected_nodes:
        if node in df.columns and node in layout:
            current_values.append(df[node].iloc[-1])
            node_labels.append(node)
            positions_x.append(layout[node][0])
            positions_y.append(layout[node][1])

    if not current_values:
        return go.Figure()

    # 创建热力图
    fig = go.Figure(data=[
        go.Scatter(
            x=positions_x,
            y=positions_y,
            mode='markers+text',
            marker=dict(
                size=25,
                color=current_values,
                colorscale='RdYlBu_r',  # 红-黄-蓝（反转，红色表示高碳势）
                showscale=True,
                colorbar=dict(
                    title='碳势 (kgCO₂/kWh)',
                    thickness=15,
                    len=0.6
                ),
                line=dict(width=2, color='white'),
                opacity=0.8
            ),
            text=node_labels,
            textposition='middle center',
            textfont=dict(color='white', size=9, family='Arial Black'),
            hovertemplate=(
                "节点: %{text}<br>"
                "碳势: %{marker.color:.3f} kgCO₂/kWh<br>"
                "<extra></extra>"
            )
        )
    ])

    # 添加连接线（简化拓扑）
    line_x = []
    line_y = []

    # 主线连接
    for i in range(17):
        if f'node_{i}' in selected_nodes and f'node_{i + 1}' in selected_nodes:
            line_x.extend([layout[f'node_{i}'][0], layout[f'node_{i + 1}'][0], None])
            line_y.extend([layout[f'node_{i}'][1], layout[f'node_{i + 1}'][1], None])

    fig.add_trace(go.Scatter(
        x=line_x,
        y=line_y,
        mode='lines',
        line=dict(color='gray', width=1, dash='dot'),
        hoverinfo='none',
        showlegend=False
    ))

    fig.update_layout(
        title_text='空间碳势分布热力图',
        title_x=0.5,
        title_font=dict(size=18),
        xaxis=dict(
            showgrid=True,
            gridwidth=0.5,
            gridcolor='lightgray',
            zeroline=False,
            showticklabels=False,
            title=''
        ),
        yaxis=dict(
            showgrid=True,
            gridwidth=0.5,
            gridcolor='lightgray',
            zeroline=False,
            showticklabels=False,
            title=''
        ),
        height=500,
        plot_bgcolor='white',
        margin=dict(l=0, r=0, t=50, b=0),
        showlegend=False
    )

    return fig


# ===================== 主应用程序 =====================
def main():
    # 页面标题
    st.markdown('<div class="main-title">🌍 IEEE 33节点配电网碳势监测系统</div>', unsafe_allow_html=True)

    # ===================== 侧边栏配置 =====================
    with st.sidebar:
        st.markdown("## ⚙️ 控制面板")

        # 节点选择
        st.markdown("### 📍 选择监测节点")
        all_nodes = [f'node_{i}' for i in range(33)]
        selected_nodes = st.multiselect(
            '选择要显示的节点:',
            options=all_nodes,
            default=['node_0', 'node_1', 'node_2', 'node_3', 'node_4', 'node_5', 'node_6', 'node_7', 'node_8',
                     'node_9'],
            help='可多选节点进行对比分析'
        )

        st.divider()

        # 仿真设置
        st.markdown("### ⏰ 仿真参数")
        sim_hours = st.slider(
            '仿真时长 (小时):',
            min_value=1,
            max_value=48,
            value=24,
            step=1,
            help='模拟的时间跨度'
        )

        st.divider()

        # 视图选项
        st.markdown("### 📊 视图选项")
        show_3d_line = st.checkbox('显示3D折线图', value=True)
        show_3d_surface = st.checkbox('显示3D曲面图', value=True)
        show_heatmap = st.checkbox('显示空间热力图', value=True)

        st.divider()

        # 操作按钮
        col1, col2 = st.columns(2)
        with col1:
            if st.button('🔄 重新计算', use_container_width=True):
                st.rerun()
        with col2:
            if st.button('📥 导出数据', use_container_width=True):
                st.info('导出功能需连接实际数据源')

        st.divider()

        # 系统信息
        st.markdown("### ℹ️ 系统信息")
        st.caption(f"数据时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        st.caption("单位: kgCO₂/kWh")
        st.caption("模型: IEEE 33节点")

    # ===================== 主显示区 =====================

    # 生成模拟数据
    try:
        df = generate_sample_carbon_data(hours=sim_hours, num_nodes=33)

        # 确保选中了节点
        if not selected_nodes:
            st.warning("⚠️ 请至少选择一个节点")
            st.stop()

        # ===================== 关键指标 =====================
        st.markdown('<div class="section-header">📈 关键性能指标</div>', unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            avg_carbon = df[selected_nodes].mean().mean()
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">全网平均碳势</div>
                <div class="metric-value" style="color: #2e7d32;">{avg_carbon:.3f}</div>
                <div>kgCO₂/kWh</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            max_val = df[selected_nodes].max().max()
            max_node = df[selected_nodes].max().idxmax()
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">最高碳势节点</div>
                <div class="metric-value" style="color: #c62828;">{max_val:.3f}</div>
                <div>{max_node}</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            min_val = df[selected_nodes].min().min()
            min_node = df[selected_nodes].min().idxmin()
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">最低碳势节点</div>
                <div class="metric-value" style="color: #2e7d32;">{min_val:.3f}</div>
                <div>{min_node}</div>
            </div>
            """, unsafe_allow_html=True)

        with col4:
            carbon_range = max_val - min_val
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">碳势波动范围</div>
                <div class="metric-value" style="color: #1565c0;">{carbon_range:.3f}</div>
                <div>kgCO₂/kWh</div>
            </div>
            """, unsafe_allow_html=True)

        # ===================== 二维时序图 =====================
        st.markdown('<div class="section-header">📉 二维时序碳势变化</div>', unsafe_allow_html=True)
        fig_2d = plot_2d_timeseries(df, selected_nodes)
        st.plotly_chart(fig_2d, use_container_width=True)

        # ===================== 三维可视化 =====================
        if show_3d_line:
            st.markdown('<div class="section-header">📊 三维碳势时序分析</div>', unsafe_allow_html=True)
            fig_3d_line = plot_3d_line_chart(df, selected_nodes)
            st.plotly_chart(fig_3d_line, use_container_width=True)

        if show_3d_surface:
            st.markdown('<div class="section-header">🗻 三维碳势曲面分布</div>', unsafe_allow_html=True)
            fig_3d_surface = plot_3d_surface_chart(df, selected_nodes)
            st.plotly_chart(fig_3d_surface, use_container_width=True)

        # ===================== 空间热力图 =====================
        if show_heatmap:
            st.markdown('<div class="section-header">🗺️ 空间碳势分布</div>', unsafe_allow_html=True)
            fig_heatmap = plot_spatial_heatmap(df, selected_nodes)
            st.plotly_chart(fig_heatmap, use_container_width=True)

        # ===================== 统计分析 =====================
        st.markdown('<div class="section-header">📈 统计分析</div>', unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["📊 描述统计", "📈 分布分析", "🔗 相关性"])

        with tab1:
            st.dataframe(
                df[selected_nodes].describe().round(4),
                use_container_width=True
            )

        with tab2:
            # 箱线图
            box_data = df[selected_nodes].melt(var_name='节点', value_name='碳势')
            fig_box = px.box(
                box_data,
                x='节点',
                y='碳势',
                title='节点碳势分布箱线图',
                color='节点'
            )
            fig_box.update_layout(height=400)
            st.plotly_chart(fig_box, use_container_width=True)

        with tab3:
            # 相关性热力图
            corr_matrix = df[selected_nodes].corr()
            fig_corr = px.imshow(
                corr_matrix,
                text_auto='.2f',
                aspect='auto',
                color_continuous_scale='RdBu',
                title='节点碳势相关性矩阵'
            )
            fig_corr.update_layout(height=500)
            st.plotly_chart(fig_corr, use_container_width=True)

        # ===================== 数据下载 =====================
        st.markdown('<div class="section-header">💾 数据导出</div>', unsafe_allow_html=True)

        col_dl1, col_dl2, col_dl3 = st.columns(3)

        with col_dl1:
            csv_data = df[['hour'] + selected_nodes].to_csv(index=False)
            st.download_button(
                label="📥 下载CSV格式",
                data=csv_data,
                file_name=f"carbon_data_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col_dl2:
            json_data = df[['hour'] + selected_nodes].to_json(orient='records', indent=2)
            st.download_button(
                label="📥 下载JSON格式",
                data=json_data,
                file_name=f"carbon_data_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json",
                use_container_width=True
            )

        with col_dl3:
            excel_data = df[['hour'] + selected_nodes].to_excel
            st.download_button(
                label="📥 下载Excel格式",
                data=df[['hour'] + selected_nodes].to_csv(index=False),
                file_name=f"carbon_data_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.ms-excel",
                use_container_width=True
            )

    except Exception as e:
        st.error(f"❌ 系统运行时发生错误: {str(e)}")
        st.exception(e)


# ===================== 运行应用程序 =====================
if __name__ == "__main__":
    main()
import launch
import launch_ros.actions


def generate_launch_description():
    return launch.LaunchDescription([
        launch_ros.actions.Node(
            package='planning_deep_learning',
            executable='dl_node_global',
            name='global_planning_dl',
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'input_source': 'perception',
                'global_path_topic': '/planning/path',
                'sample_spacing_m': 0.5,
                'stateful_lstm': False,
                'use_corridor_gate': True,
                'enable_plot': False,
            }],
        ),
    ])

import pandas as pd
from pathlib import Path

import matplotlib.pyplot as plt
from sekupy.results import apply_function, filter_dataframe

# Placeholder paths for the two folders
group1 = "HC"
group2 = "MS"

mapping = {'9': "HC", "M": "MS"}

fixed_segments = {
    'iOrb': (0, 36),
    'iCan': (37, 47),
    'iCran': (48, 73),
    'OC': (74, 84),
    'OT': (85, 101)
}

df = pd.read_excel(Path(f"/home/robbis/Downloads/CSA_slice_iso.xlsx"))

# Merge the two dataframes
df['group'] = [mapping[s[0]] for s in df['subject']]

df_filtered = filter_dataframe(df, image_type=['normalized'])
df_average = apply_function(df_filtered, keys=['group', 'current_slice_yz', 'segment_name', 'subject'], fx=np.mean, attr='area')
df_average = apply_function(df_average, keys=['group', 'current_slice_yz'], fx=np.mean, attr='area')

# Create the line plot that has the x-axis as current_slice_yz, y-axis as area, and different lines for each group
fig, ax = plt.subplots(figsize=(10, 6))
for group in df_average['group'].unique():
    group_data = df_average[df_average['group'] == group]
    ax.plot(group_data['current_slice_yz'][5:], 
             group_data['area'][5:], 
             label=group, 
             color='royalblue' if group == 'HC' else 'salmon',
             lw=4.)
    
    
df_segment = df_filtered[df_filtered['group'] == 'HC']
segment_max = apply_function(df_segment, keys=['segment_name'], fx=np.max, attr='current_slice_yz')
segment_min = apply_function(df_segment, keys=['segment_name'], fx=np.min, attr='current_slice_yz')
    
for i, segment in enumerate(segment_max['segment_name'].values):  # Skip first segment
    lower_boundary = fixed_segments[segment][0]
    higher_boundary = fixed_segments[segment][1]
    mid = (lower_boundary + higher_boundary) / 2
        
    ax.axvline(x=higher_boundary, color='gray', 
               alpha=0.6, linewidth=.5, linestyle='--')
                
    # Add segment labels
    area_y_max = df_average[(df_average['current_slice_yz'] > lower_boundary) & \
        (df_average['current_slice_yz'] < higher_boundary)]['area'].max()
    line_max_segment = area_y_max + (area_y_max * 0.05)
    
    print(lower_boundary, higher_boundary, mid, line_max_segment)

    ax.text(mid, line_max_segment, segment, 
            horizontalalignment='center',
            color='gray', fontsize=14)
        

ax.set_xlabel('Distance from eye bulb (mm)')
ax.set_ylabel('Area (mm²)')
ax.set_ylim(5, 20)
ax.set_title('Average Area by Group')
ax.legend(fontsize=14)
plt.tight_layout()
plt.show()

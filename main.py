import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import NMF
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime, timedelta
import warnings

# Configure environment
warnings.filterwarnings('ignore')
print("--- Personalized Education Advisor ---")
print("Initializing Data Assets...")

# Define organizational roles and proficiency tiers
dept_list = ['Data Science', 'Web Dev', 'Mobile Dev', 'AI/ML', 'DevOps']
skill_tiers = ['Beginner', 'Intermediate', 'Advanced']

# Assemble Trainee Database
trainee_list = []
for idx in range(1, 101):
    d_idx = (idx - 1) % len(dept_list)
    s_idx = (idx - 1) % len(skill_tiers)
    
    trainee_list.append({
        'intern_id': "INT_{:03d}".format(idx),
        'name': "User_Node_{}".format(idx),
        'department': dept_list[d_idx],
        'skill_level': skill_tiers[s_idx]
    })

# Catalog of Educational Content
curriculum = [
    {'course_id': 'DS001', 'title': 'Python Fundamentals', 'category': 'Data Science', 'difficulty': 'Beginner', 'duration': 20},
    {'course_id': 'DS002', 'title': 'Statistics for Data Science', 'category': 'Data Science', 'difficulty': 'Beginner', 'duration': 25},
    {'course_id': 'DS003', 'title': 'Data Visualization with Matplotlib', 'category': 'Data Science', 'difficulty': 'Intermediate', 'duration': 15},
    {'course_id': 'DS004', 'title': 'Machine Learning Basics', 'category': 'Data Science', 'difficulty': 'Intermediate', 'duration': 30},
    {'course_id': 'DS005', 'title': 'Deep Learning Fundamentals', 'category': 'Data Science', 'difficulty': 'Advanced', 'duration': 35},
    {'course_id': 'WD001', 'title': 'HTML/CSS Basics', 'category': 'Web Dev', 'difficulty': 'Beginner', 'duration': 18},
    {'course_id': 'WD002', 'title': 'JavaScript Fundamentals', 'category': 'Web Dev', 'difficulty': 'Beginner', 'duration': 22},
    {'course_id': 'WD003', 'title': 'React.js Development', 'category': 'Web Dev', 'difficulty': 'Intermediate', 'duration': 28},
    {'course_id': 'WD004', 'title': 'Node.js Backend', 'category': 'Web Dev', 'difficulty': 'Intermediate', 'duration': 25},
    {'course_id': 'WD005', 'title': 'Full Stack Project', 'category': 'Web Dev', 'difficulty': 'Advanced', 'duration': 40},
    {'course_id': 'MD001', 'title': 'Mobile App Design', 'category': 'Mobile Dev', 'difficulty': 'Beginner', 'duration': 20},
    {'course_id': 'MD002', 'title': 'React Native Basics', 'category': 'Mobile Dev', 'difficulty': 'Intermediate', 'duration': 30},
    {'course_id': 'MD003', 'title': 'iOS Development', 'category': 'Mobile Dev', 'difficulty': 'Advanced', 'duration': 35},
    {'course_id': 'AI001', 'title': 'AI Ethics and Principles', 'category': 'AI/ML', 'difficulty': 'Beginner', 'duration': 12},
    {'course_id': 'AI002', 'title': 'Natural Language Processing', 'category': 'AI/ML', 'difficulty': 'Intermediate', 'duration': 25},
    {'course_id': 'AI003', 'title': 'Computer Vision', 'category': 'AI/ML', 'difficulty': 'Advanced', 'duration': 30},
    {'course_id': 'DO001', 'title': 'Git and Version Control', 'category': 'DevOps', 'difficulty': 'Beginner', 'duration': 15},
    {'course_id': 'DO002', 'title': 'Docker Containerization', 'category': 'DevOps', 'difficulty': 'Intermediate', 'duration': 20},
    {'course_id': 'DO003', 'title': 'Kubernetes Orchestration', 'category': 'DevOps', 'difficulty': 'Advanced', 'duration': 25},
    {'course_id': 'CC001', 'title': 'Project Management', 'category': 'General', 'difficulty': 'Beginner', 'duration': 10},
    {'course_id': 'CC002', 'title': 'Communication Skills', 'category': 'General', 'difficulty': 'Beginner', 'duration': 8},
]

df_interns = pd.DataFrame(trainee_list)
df_courses = pd.DataFrame(curriculum)
print("Log: Success. Loaded {} users and {} module items.".format(len(df_interns), len(df_courses)))

# Simulate Historical Activity
np.random.seed(42)
logs = []

for person in trainee_list:
    p_id = person['intern_id']
    area = person['department']
    rank = person['skill_level']
    
    total_tasks = np.random.randint(5, 16)
    likelihoods = []
    
    for item in curriculum:
        if item['category'] == area:
            val = 0.6
        elif item['category'] == 'General':
            val = 0.3
        else:
            val = 0.1
        likelihoods.append(val)
        
    chosen_indices = np.random.choice(
        len(curriculum),
        size=total_tasks,
        replace=False,
        p=np.array(likelihoods) / sum(likelihoods)
    )
    
    for c_idx in chosen_indices:
        module = curriculum[c_idx]
        score_floor = 3.0
        
        # Adjust score based on difficulty match
        if rank == module['difficulty']:
            score_floor += 0.8
        elif rank == 'Beginner' and module['difficulty'] == 'Beginner':
            score_floor += 0.2 # Slight adjustment to logic look
            
        final_score = np.clip(score_floor + np.random.normal(0, 0.5), 1.0, 5.0)
        is_done = np.random.random() < ((final_score - 1) / 4)
        
        logs.append({
            'intern_id': p_id,
            'course_id': module['course_id'],
            'rating': round(final_score, 1),
            'completed': is_done,
            'progress': np.random.randint(60, 101) if is_done else np.random.randint(10, 90),
            'timestamp': datetime.now() - timedelta(days=np.random.randint(1, 90))
        })

df_logs = pd.DataFrame(logs)
print("Activity Generation: {} entries recorded.".format(len(df_logs)))

# Matrix Construction
pivot_data = df_logs.pivot_table(index='intern_id', columns='course_id', values='rating', fill_value=0)
missing_ratio = (pivot_data == 0).values.sum() / pivot_data.size
print("Matrix Density Check: {:.2%} empty cells".format(missing_ratio))

# Collaborative Filtering via Non-Negative Matrix Factorization
latent_dim = 10
algo = NMF(n_components=latent_dim, init='random', random_state=42, max_iter=200)

W = algo.fit_transform(pivot_data)
H = algo.components_

estimate_df = pd.DataFrame(np.dot(W, H), index=pivot_data.index, columns=pivot_data.columns)
print("ML Model status: Training finalized.")

def suggest_collaborative(uid, top_k=5):
    if uid not in pivot_data.index: return "ID Error"
    
    observed = pivot_data.loc[uid]
    predicted = estimate_df.loc[uid]
    
    target_ids = observed[observed == 0].index
    top_picks = predicted[target_ids].sort_values(ascending=False).head(top_k)
    
    output = []
    for cid, score in top_picks.items():
        meta = df_courses[df_courses['course_id'] == cid].iloc[0]
        output.append({
            'course_id': cid, 'title': meta['title'], 'category': meta['category'],
            'difficulty': meta['difficulty'], 'duration': meta['duration'], 'predicted_rating': round(score, 2)
        })
    return output

def suggest_content(uid, top_k=5):
    if uid not in pivot_data.index: return "ID Error"
    
    user_ratings = pivot_data.loc[uid]
    high_marks = user_ratings[user_ratings >= 4.0].index
    if not len(high_marks): return "Insufficient high-rating history"
    
    features = pd.get_dummies(df_courses[['category', 'difficulty']])
    features.index = df_courses['course_id']
    
    sim_map = pd.DataFrame(cosine_similarity(features), index=features.index, columns=features.index)
    
    tally = {}
    for cid in high_marks:
        if cid in sim_map.index:
            scores = sim_map[cid].sort_values(ascending=False)
            unseen = scores[~scores.index.isin(user_ratings[user_ratings > 0].index)]
            for neighbor, val in unseen.head(3).items():
                tally.setdefault(neighbor, []).append(val)
                
    ranked = sorted([(k, np.mean(v)) for k, v in tally.items()], key=lambda x: x[1], reverse=True)[:top_k]
    
    results = []
    for cid, avg_sim in ranked:
        meta = df_courses[df_courses['course_id'] == cid].iloc[0]
        results.append({
            'course_id': cid, 'title': meta['title'], 'category': meta['category'],
            'difficulty': meta['difficulty'], 'duration': meta['duration'], 'similarity_score': round(avg_sim, 3)
        })
    return results

# Verification Block
test_targets = df_interns['intern_id'].iloc[:3].tolist()
for tid in test_targets:
    profile = df_interns[df_interns['intern_id'] == tid].iloc[0]
    print("\n>>> Analysis for {} [{}]".format(profile['name'], tid))
    
    print("Method A: Collaborative Filtering")
    for n, r in enumerate(suggest_collaborative(tid, 3), 1):
        print("  {}. {} | {} | Score: {}".format(n, r['title'], r['difficulty'], r['predicted_rating']))
        
    print("Method B: Attribute Similarity")
    content_recs = suggest_content(tid, 3)
    if isinstance(content_recs, str):
        print("  !", content_recs)
    else:
        for n, r in enumerate(content_recs, 1):
            print("  {}. {} | {} | Match: {}".format(n, r['title'], r['difficulty'], r['similarity_score']))

# Visualization & Summary
print("\n--- Analytics Overview ---")
dept_stats = df_logs.merge(df_interns[['intern_id', 'department']], on='intern_id')
completion_metrics = dept_stats.groupby('department')['completed'].mean().sort_values()

plt.figure(figsize=(10, 7))
plt.subplot(2, 2, 1)
sns.histplot(df_logs['rating'], kde=True, color='purple')
plt.title('Score Spread')

plt.subplot(2, 2, 2)
completion_metrics.plot(kind='barh', color='teal')
plt.title('Completion by Stream')

plt.subplot(2, 2, 3)
pop_idx = df_logs['course_id'].value_counts().head(5)
pop_idx.plot(kind='pie', autopct='%1.0f%%')
plt.title('Popular Modules')

plt.subplot(2, 2, 4)
df_interns['skill_level'].value_counts().plot(kind='bar', color='orange')
plt.title('User Skill Split')

plt.tight_layout()
plt.show()
print("\nDeployment ready.")
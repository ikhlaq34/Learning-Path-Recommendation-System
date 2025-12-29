# Learning-Path-Recommendation-System
This system utilizes NMF-based Matrix Factorization and Cosine Similarity to analyze intern performance and course metadata, generating personalized learning paths through collaborative and content-based filtering. It includes a built-in simulation and visualization suite to track departmental progress and engagement metrics in real-time.
This Learning Path Recommendation System is a sophisticated data-driven tool designed to personalize professional development for interns within a corporate environment. By leveraging machine learning and data analytics, the system bridges the gap between available educational resources and the specific needs of individual users based on their departmental roles and current proficiency levels.

The engine utilizes two primary recommendation strategies to ensure diverse and accurate suggestions:

1. Collaborative Filtering (Matrix Factorization)
The system employs Non-Negative Matrix Factorization (NMF) to analyze the "interaction matrix" (the relationship between interns and course ratings). By decomposing this matrix into latent features, the model identifies hidden patterns in user behavior. It can predict how an intern might rate a course they haven't taken yet by comparing them to similar users. If "Intern A" and "Intern B" share similar tastes, the system will recommend courses enjoyed by Intern B to Intern A.

2. Content-Based Filtering
This method focuses on the attributes of the items themselves. By calculating the Cosine Similarity between courses based on metadata like "Category" and "Difficulty," the system finds content that is structurally similar to what an intern has already liked. This ensures that a Data Science intern who enjoys "Python Fundamentals" is naturally guided toward "Statistics" or "Machine Learning."

3. Data Simulation and Analytics
The script includes a robust simulation layer that generates synthetic "interaction logs," including course completion rates, progress percentages, and timestamps. This allows for real-time performance tracking and system validation. The integrated visualization suite provides a macro-view of the ecosystem, displaying rating distributions, completion rates by department, and enrollment popularity.

Ultimately, this system transforms a static list of courses into a dynamic, evolving learning journey, ensuring that every intern receives a path tailored to their unique career trajectory and skill gap.

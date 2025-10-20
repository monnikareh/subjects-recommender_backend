# BERTopic-based Course Categorization System

This system provides an advanced course categorization solution using BERTopic, which combines BERT embeddings with clustering algorithms to automatically discover meaningful topics in course data.

## Features

### 🚀 **Three Categorization Approaches**

1. **Pure BERTopic**: Automatic topic discovery without predefined categories
2. **Guided BERTopic**: Use predefined categories as guidance for topic modeling
3. **Hybrid Approach**: Combine BERTopic with manual labels for specific courses

### 🎯 **Key Capabilities**

- **Automatic Topic Discovery**: BERTopic automatically finds the optimal number of topics
- **Predefined Categories**: Support for custom category definitions
- **Manual Override**: Ability to manually label specific courses
- **Confidence Scoring**: Provides confidence scores for each categorization
- **Visualization**: Built-in topic visualization capabilities
- **Model Persistence**: Save and load trained models
- **Small Dataset Support**: Optimized for datasets with few samples

## Installation

The system requires the following dependencies (already included in `requirements.txt`):

```bash
pip install bertopic==0.15.0
pip install sentence-transformers==3.4.0
pip install scikit-learn==1.3.0
pip install umap-learn==0.5.3
```

## Quick Start

### Basic Usage

```python
from bertopic_categorizer import BERTopicCategorizer
import pandas as pd

# Load your course data
courses_df = pd.read_csv('your_courses.csv')

# Initialize categorizer
categorizer = BERTopicCategorizer(
    embedding_model="all-MiniLM-L6-v2",
    min_topic_size=3,
    use_predefined=False
)

# Categorize courses
result = categorizer.categorize_courses(courses_df)

# View results
print(result[['course_name_en', 'Category', 'Confidence']])
```

### Guided Categorization

```python
# Define your categories
predefined_categories = [
    "Machine Learning & AI",
    "Software Engineering", 
    "Mathematics & Statistics",
    "Networks & Security",
    "Database & Data Management",
    "Other"
]

# Initialize with predefined categories
categorizer = BERTopicCategorizer(
    embedding_model="all-MiniLM-L6-v2",
    min_topic_size=2,
    n_topics=len(predefined_categories),
    predefined_categories=predefined_categories,
    use_predefined=True
)

# Categorize courses
result = categorizer.categorize_courses(courses_df)
```

### Hybrid Approach with Manual Labels

```python
# Define manual labels for specific courses
manual_labels = {
    'ML001': 'Machine Learning & AI',
    'AI001': 'Machine Learning & AI',
    'MATH001': 'Mathematics & Statistics'
}

# Categorize with manual overrides
result = categorizer.categorize_courses(courses_df, manual_labels=manual_labels)
```

## Configuration Options

### BERTopicCategorizer Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embedding_model` | str | "all-MiniLM-L6-v2" | Sentence transformer model for embeddings |
| `min_topic_size` | int | 5 | Minimum number of documents per topic |
| `n_topics` | int | None | Number of topics (for predefined categories) |
| `predefined_categories` | List[str] | None | List of predefined category names |
| `use_predefined` | bool | False | Whether to use predefined categories |

### Supported Embedding Models

- `all-MiniLM-L6-v2` (default, fast and efficient)
- `all-mpnet-base-v2` (higher quality, slower)
- `paraphrase-multilingual-MiniLM-L12-v2` (multilingual support)

## Advanced Features

### Topic Analysis

```python
# Get topic information
topic_info = categorizer.get_topic_info()
print(topic_info)

# Get representative words for a topic
words = categorizer.get_topic_words(topic_id=0, n_words=10)
print([word for word, _ in words])

# Get representative documents for a topic
docs = categorizer.get_topic_documents(topic_id=0, n_docs=5)
print(docs)
```

### Visualization

```python
# Create topic visualization
categorizer.visualize_topics(save_path='topics_visualization.html')

# Create bar chart for specific topic
categorizer.visualize_barchart(topic_id=0, save_path='topic_barchart.html')
```

### Model Persistence

```python
# Save trained model
categorizer.save_model('my_bertopic_model')

# Load saved model
categorizer = BERTopicCategorizer()
categorizer.load_model('my_bertopic_model')
```

### Category Distribution

```python
# Get distribution of courses across categories
distribution = categorizer.get_category_distribution()
print(distribution)
```

## Data Format

The system expects a pandas DataFrame with the following columns:

| Column | Description | Required |
|--------|-------------|----------|
| `course_code` | Unique course identifier | Yes |
| `course_name_en` | Course name in English | Yes |
| `goals_en` | Course goals in English | No |
| `outline_en` | Course outline in English | No |
| `learning_outcomes_en` | Learning outcomes in English | No |

## Performance Considerations

### Small Datasets
- The system is optimized for small datasets (5-50 courses)
- Uses reduced UMAP parameters for better performance
- Automatically handles cases with fewer samples than requested clusters

### Large Datasets
- For datasets with 100+ courses, consider increasing `min_topic_size`
- Use more powerful embedding models for better quality
- Consider using GPU acceleration for faster processing

## Comparison with Original Supervised BERT

| Feature | Original Supervised BERT | BERTopic Categorizer |
|---------|-------------------------|---------------------|
| **Topic Discovery** | Manual rule-based | Automatic |
| **Categories** | Fixed predefined | Flexible (auto + predefined) |
| **Training** | Requires fine-tuning | No training needed |
| **Interpretability** | High (rule-based) | High (topic words) |
| **Scalability** | Limited by training data | Scales with data size |
| **Customization** | Manual rule updates | Automatic + manual override |

## Example Results

### Pure BERTopic Results
```
Course: Machine Learning -> Category: -1_algebra_linear_learning_ml
Course: Database Design -> Category: 0_design_ai_database_implement
Course: Software Engineering -> Category: 1_network_software_security_development
```

### Guided BERTopic Results
```
Course: Machine Learning -> Category: Machine Learning & AI
Course: Database Design -> Category: Database & Data Management
Course: Software Engineering -> Category: Software Engineering
```

### Hybrid Approach Results
```
Course: Machine Learning -> Category: Machine Learning & AI (Manual)
Course: Database Design -> Category: Database & Data Management (Auto)
Course: Software Engineering -> Category: Software Engineering (Auto)
```

## Troubleshooting

### Common Issues

1. **UMAP Error with Small Datasets**
   - The system automatically handles this with reduced UMAP parameters
   - If issues persist, try reducing `min_topic_size`

2. **Too Many Clusters for Dataset Size**
   - Ensure `n_topics` ≤ number of courses
   - Use fewer predefined categories for small datasets

3. **Low Confidence Scores**
   - This is normal for automatic topic discovery
   - Consider using guided approach with predefined categories

### Performance Tips

1. **For Better Quality**: Use `all-mpnet-base-v2` embedding model
2. **For Speed**: Use `all-MiniLM-L6-v2` (default)
3. **For Multilingual**: Use `paraphrase-multilingual-MiniLM-L12-v2`

## Files

- `bertopic_categorizer.py`: Main BERTopic categorizer class
- `run_bertopic_categorization.py`: Example usage script
- `embedding_categorizer.py`: Simple BERTopic wrapper (legacy)

## Dependencies

- `bertopic==0.15.0`: Topic modeling library
- `sentence-transformers==3.4.0`: Embedding models
- `scikit-learn==1.3.0`: Clustering algorithms
- `umap-learn==0.5.3`: Dimensionality reduction
- `pandas`: Data manipulation
- `numpy`: Numerical operations

## License

This system is part of the subjects-recommender project and follows the same license terms.





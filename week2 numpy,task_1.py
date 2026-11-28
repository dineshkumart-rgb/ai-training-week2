
import numpy as np

# 1. Create NumPy array
marks = np.array([
    [70, 80, 90],
    [60, 75, 85],
    [88, 92, 79],
    [55, 65, 70]
])

# Print shape, dtype and size
print("Shape:", marks.shape)
print("Data type:", marks.dtype)
print("Size:", marks.size)

# 2. Indexing and slicing
print("\nFirst two students and last subject:")
print(marks[:2, -1])

# 3. Student averages (axis=1)
student_avg = np.mean(marks, axis=1)
print("\nStudent averages:", np.round(student_avg, 2))

# 4. Subject averages (axis=0)
subject_avg = np.mean(marks, axis=0)
print("Subject averages:", subject_avg)

# 5. Broadcasting - Add 5 grace marks
grace_marks = marks + 5
print("\nMarks after adding 5 grace marks:")
print(grace_marks)

# 6. Weighted scores using np.dot()
weights = np.array([0.3, 0.3, 0.4])

weighted_scores = np.dot(marks, weights)
print("\nWeighted scores:", weighted_scores)

# 7. Reshape np.arange(12) into 3x4
array = np.arange(12)
reshaped_array = array.reshape(3, 4)

print("\nOriginal array:")
print(array)

print("\nReshaped array (3x4):")
print(reshaped_array)

# 8. Sum of all marks
print("\nTotal marks:", np.sum(marks))

print("\nProgram completed successfully!")

import textdistance
import streamlit as st
import string

from config import DATA_DIR


# Function to preprocess and load correct words from the provided data file
def load_correct_words(file_path):
    with open(file_path, 'r') as file:
        correct_words = []
        for line in file:
            words = line.split()
            for word in words:
                # Remove punctuation and convert to lowercase
                cleaned_word = word.translate(str.maketrans('', '', string.punctuation)).lower()
                correct_words.append(cleaned_word)
    return correct_words


# Calculate Jaccard similarity between two words
def jaccard_similarity(word1, word2):
    return textdistance.jaccard.normalized_similarity(word1, word2)


# Get suggestions for an input word
def get_suggestions(input_word, correct_words):
    input_word = input_word.lower()  # Convert input to lowercase for case-insensitive matching

    if input_word in correct_words:
        return []  # Return an empty list for correctly spelled words

    suggestions = set()  # Use a set to store unique suggestions

    for word in correct_words:
        word_lower = word.lower()  # Convert each word to lowercase for case-insensitive matching
        similarity = jaccard_similarity(input_word, word_lower)
        suggestions.add((word, similarity))

    # Convert the set to a list and sort it by similarity
    suggestions = sorted(suggestions, key=lambda x: x[1], reverse=True)[:5]
    return [suggestion[0] for suggestion in suggestions]


def main():
    st.title("Autocorrect App")

    # Load correct words
    correct_words = load_correct_words(DATA_DIR / "book.txt")

    # Input word
    input_word = st.text_input("Enter a word:")

    if st.button("Get Suggestions"):
        suggestions = get_suggestions(input_word, correct_words)

        if suggestions:
            st.write("Suggestions:")
            for suggestion in suggestions:
                st.write("- " + suggestion)
        else:
            st.write("The word is correctly spelled!")


if __name__ == "__main__":
    main()

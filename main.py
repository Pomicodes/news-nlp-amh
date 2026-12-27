from utils.preprocessor import clean_dataset, split_dataset
from utils.loader import load_data
from utils.stats import total_word_count, avg_word_count
        
def main():
    # Load the dataset
    dataset = clean_dataset(load_data())

    # Dataset Analysis
    size = len(dataset)
    total_article_word, total_summary_word = total_word_count(dataset)
    avg_article_word, avg_summary_word = avg_word_count(total_article_word, total_summary_word, size)

    print(f"Number of articles: {size}")
    print(f"Number of reference summaries: {size}")
    print(f"Total words in the articles: {total_article_word} \nTotal words in the summary : {total_summary_word}")
    print(f"Average words in an article: {avg_article_word} \nAverage words in summary: {avg_summary_word}")

    # Split the dataset
    train_dataset, validate_dataset, test_dataset = split_dataset(dataset, size)

    

    

    
    

    
    

    
    
if __name__ == "__main__":
    main()

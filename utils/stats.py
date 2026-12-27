

def total_word_count(dataset:list[dict]) -> list[int]:
    article_word_cnt, summary_word_cnt = 0 , 0
    for data in dataset:
        article_word_cnt += len(data["text"].split())
        summary_word_cnt += len(data["summary"].split())
            
    return [article_word_cnt, summary_word_cnt]

def avg_word_count(total_article_word, total_summary_word, size) -> list[int]:
    return [total_article_word // size, total_summary_word // size]

    
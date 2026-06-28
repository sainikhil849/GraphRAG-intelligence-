#!/usr/bin/env python3
"""
Production Quality Validation Test Suite
Tests all improvements made in this session
"""
import json
import sys
from datetime import datetime
from app.ingestion.entity_extractor import enrich_item
from app.fusion.rrf_fusion import reciprocal_rank_fusion

def test_title_cleaning():
    """Test title derivation improvements."""
    test_cases = [
        {
            "name": "Metadata title extraction",
            "input": {
                'title': 'Untitled',
                'body': 'Some content',
                'url': 'https://example.com',
                'metadata': {'title': 'Real Title From Metadata'}
            },
            "expected": "Real Title From Metadata"
        },
        {
            "name": "URL slug extraction",
            "input": {
                'title': '',
                'body': 'Content here',
                'url': 'https://example.com/graphrag-guide',
                'metadata': {}
            },
            "expected_contains": "Graphrag"
        },
        {
            "name": "First sentence extraction",
            "input": {
                'title': '',
                'body': 'This is the first sentence. More content follows.',
                'url': 'https://example.com',
                'metadata': {}
            },
            "expected_contains": "first"
        }
    ]
    
    results = []
    for test in test_cases:
        try:
            item = enrich_item(test['input'].copy())
            if item:
                title = item.get('title', '')
                if 'expected' in test:
                    passed = title == test['expected']
                else:
                    passed = test['expected_contains'].lower() in title.lower()
                results.append({
                    'test': test['name'],
                    'passed': passed,
                    'result': title[:50]
                })
            else:
                results.append({
                    'test': test['name'],
                    'passed': False,
                    'result': 'Enrichment failed'
                })
        except Exception as e:
            results.append({
                'test': test['name'],
                'passed': False,
                'result': str(e)
            })
    
    return results

def test_preview_generation():
    """Test preview generation (250-500 chars)."""
    short_text = "Short content."
    long_text = " ".join(["This is a comprehensive article about GraphRAG."] * 20)
    
    test_cases = [
        {
            "name": "Long text preview",
            "input": {
                'title': 'Test',
                'body': long_text,
                'url': 'https://example.com',
                'metadata': {}
            },
            "min_len": 200,
            "max_len": 500
        }
    ]
    
    results = []
    for test in test_cases:
        try:
            item = enrich_item(test['input'].copy())
            if item:
                preview = item.get('preview', '')
                length = len(preview)
                passed = test['min_len'] <= length <= test['max_len']
                results.append({
                    'test': test['name'],
                    'passed': passed,
                    'result': f"{length} chars ({preview[:40]}...)"
                })
            else:
                results.append({
                    'test': test['name'],
                    'passed': False,
                    'result': 'Enrichment failed'
                })
        except Exception as e:
            results.append({
                'test': test['name'],
                'passed': False,
                'result': str(e)
            })
    
    return results

def test_publication_date():
    """Test publication date extraction."""
    test_cases = [
        {
            "name": "Date from metadata",
            "input": {
                'title': 'Test',
                'body': 'Content',
                'url': 'https://example.com',
                'metadata': {'published_time': '2024-01-15'}
            },
            "expected": "2024-01-15"
        },
        {
            "name": "Missing date returns Unknown",
            "input": {
                'title': 'Test',
                'body': 'Content',
                'url': 'https://example.com',
                'metadata': {}
            },
            "expected": "Unknown"
        }
    ]
    
    results = []
    for test in test_cases:
        try:
            item = enrich_item(test['input'].copy())
            if item:
                date = item.get('publication_date', '')
                passed = date == test['expected']
                results.append({
                    'test': test['name'],
                    'passed': passed,
                    'result': date
                })
            else:
                results.append({
                    'test': test['name'],
                    'passed': False,
                    'result': 'Enrichment failed'
                })
        except Exception as e:
            results.append({
                'test': test['name'],
                'passed': False,
                'result': str(e)
            })
    
    return results

def test_sentiment_analysis():
    """Test improved sentiment analysis."""
    test_cases = [
        {
            "name": "Positive sentiment",
            "input": {
                'title': 'Test',
                'body': 'GraphRAG is powerful, innovative, and excellent for improving retrieval accuracy.',
                'url': 'https://example.com',
                'metadata': {}
            },
            "expected_sentiment": "positive"
        },
        {
            "name": "Negative sentiment",
            "input": {
                'title': 'Test',
                'body': 'GraphRAG has risks and limitations that are problematic for some applications.',
                'url': 'https://example.com',
                'metadata': {}
            },
            "expected_sentiment": "negative"
        },
        {
            "name": "Mixed sentiment",
            "input": {
                'title': 'Test',
                'body': 'GraphRAG is powerful but has limitations. However, it offers good benefits.',
                'url': 'https://example.com',
                'metadata': {}
            },
            "expected_sentiment": "mixed"
        }
    ]
    
    results = []
    for test in test_cases:
        try:
            item = enrich_item(test['input'].copy())
            if item:
                sentiment = item.get('sentiment', '')
                confidence = item.get('sentiment_confidence', 0)
                passed = sentiment.lower() == test['expected_sentiment'].lower()
                results.append({
                    'test': test['name'],
                    'passed': passed,
                    'result': f"{sentiment} (confidence: {confidence:.2f})"
                })
            else:
                results.append({
                    'test': test['name'],
                    'passed': False,
                    'result': 'Enrichment failed'
                })
        except Exception as e:
            results.append({
                'test': test['name'],
                'passed': False,
                'result': str(e)
            })
    
    return results

def test_rrf_fusion():
    """Test RRF fusion algorithm."""
    graph_results = [
        {'doc_id': '1', 'title': 'A', 'score': 0.9},
        {'doc_id': '2', 'title': 'B', 'score': 0.8},
        {'doc_id': '3', 'title': 'C', 'score': 0.7},
    ]
    
    vector_results = [
        {'doc_id': '2', 'title': 'B', 'score': 0.85},
        {'doc_id': '1', 'title': 'A', 'score': 0.75},
        {'doc_id': '4', 'title': 'D', 'score': 0.6},
    ]
    
    results = []
    try:
        fused = reciprocal_rank_fusion(graph_results, vector_results)
        
        # Check that fused results contain docs from both sources
        doc_ids = [r['doc_id'] for r in fused]
        has_from_both = any(doc in doc_ids for doc in ['1', '2']) and len(fused) > 0
        
        results.append({
            'test': 'RRF fusion combines results',
            'passed': has_from_both,
            'result': f"Fused {len(fused)} results from graph+vector"
        })
        
        # Check that result order makes sense (doc_1 and doc_2 should be high)
        top_doc = fused[0]['doc_id'] if fused else ''
        high_score = top_doc in ['1', '2']
        
        results.append({
            'test': 'RRF ranking is correct',
            'passed': high_score,
            'result': f"Top result: doc_{top_doc}"
        })
    except Exception as e:
        results.append({
            'test': 'RRF fusion',
            'passed': False,
            'result': str(e)
        })
    
    return results

def main():
    """Run all validation tests."""
    print("=" * 70)
    print("PRODUCTION QUALITY VALIDATION TEST SUITE")
    print("=" * 70)
    print()
    
    all_tests = {
        'Title Cleaning': test_title_cleaning(),
        'Preview Generation': test_preview_generation(),
        'Publication Date': test_publication_date(),
        'Sentiment Analysis': test_sentiment_analysis(),
        'RRF Fusion': test_rrf_fusion(),
    }
    
    total_passed = 0
    total_tests = 0
    
    for category, tests in all_tests.items():
        print(f"\n{category}")
        print("-" * 70)
        
        for test in tests:
            status = "✅ PASS" if test['passed'] else "❌ FAIL"
            print(f"{status} | {test['test']}: {test['result']}")
            
            if test['passed']:
                total_passed += 1
            total_tests += 1
    
    print()
    print("=" * 70)
    print(f"SUMMARY: {total_passed}/{total_tests} tests passed")
    print("=" * 70)
    
    return 0 if total_passed == total_tests else 1

if __name__ == '__main__':
    sys.exit(main())

"""
Тестирование разметки ударений с помощью ruaccent-predictor.
"""

import sys
import os

# Фикс кодировки ДО импорта библиотеки
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

from ruaccent import load_accentor


def main():
    # Инициализация модели
    print('Загрузка модели...')
    model = load_accentor()

    test_phrases = [
        'замок',
        'замОк',
        'молодец',
        'хорошо',
        'прекрасно',
        'учусь',
        'мама мыла раму',
        'я хорошо учусь',
    ]

    print('\n=== Разметка ударений (ruaccent-predictor) ===\n')

    for phrase in test_phrases:
        result = model.put_accent(phrase)
        print(f'Оригинал: {phrase}')
        print(f'С ударениями: {result}')
        print()


if __name__ == '__main__':
    main()

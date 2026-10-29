## to play the game
https://chess-bro.onrender.com

## FastAPI Swagger UI (API Documentation)
https://chess-bro.onrender.com/docs


## test baysian estimator
true  chosen |  est@5  est@10  est@20  est@40 | moves to stay within +-150 (median of 30 seeds)
 800     800 |    854     821     834     848 | 25
 800    1200 |   1113    1023     989     974 | not reached
1400    1400 |   1511    1467    1505    1481 | 35
1400     900 |   1230    1194    1357    1370 | not reached
1800    1000 |   1548    1621    1937    1983 | not reached
 600    1500 |   1179     915     822     762 | not reached

Player changes midway: 800 for 25 moves, then 1600 for 25 moves (chosen level 800)
  after move 10: median estimate 870
  after move 25: median estimate 866
  after move 30: median estimate 1042
  after move 35: median estimate 1464
  after move 40: median estimate 1835
  after move 50: median estimate 1904

Example summary after 20 moves of a true-1000 player: {'mean': 1101, 'sd': 193, 'lo': 850, 'hi': 1350, 'map': 1100, 'moves_used': 20}
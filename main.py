""" always do after work session:
git add .
git commit -m "describe what changed"
git push
"""
"""
plan
find data - 
    artist - follower counts, follower locations, top streaming songs, engagement (social media)
             prev shows, prev tours...
    venues - capacity, location, booking history, ticket history
    
    make a formula that puts all of this together to produce est. # of tickets sold
    
    frontend
    
Column	                Meaning	                                Type        Realistic range	        Real source later
artist_listeners	    Artist’s total Last.fm listeners	    int 	    5,000 to 1,500,000	    Last.fm API
venue_capacity	        Max tickets	                            int 	    100 to 2,000	        Venue websites
ticket_price	        Base ticket price	                    dollars	    $10 to $60	            Ticket pages
metro_population	    Population of the city’s metro area	    int	        50,000 to 6,500,000	    US Census
college_students_nearby	Students enrolled within ~25 miles	    int	        0 to 80,000	            College enrollment data (IPEDS)
is_weekend	            Fri or Sat show?	                    binary      1 = yes, 0 = no	0 or 1	user input
show_time               time show starts                        float       0-24                    user input
pct_sold                fraction of tickets sold                float       0-1                     tickets sold / venu capactiy
tickets_sold            # of tickets sold                       int         0-venu_capctiy          raw data
    """

import pandas as pd
df = pd.read_csv("synthetic_shows.csv")



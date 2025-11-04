import pandas as pd
import numpy as np

class FeatureEngineer:
    """Create new features from existing data"""
    
    def __init__(self, df):
        self.df = df.copy()
    
    def create_age_features(self):
        """Create age-related features"""
        current_year = 2024
        
        if 'Built Year' in self.df.columns:
            self.df['house_age'] = current_year - self.df['Built Year']
        
        if 'Renovation Year' in self.df.columns:
            self.df['is_renovated'] = (self.df['Renovation Year'] > 0).astype(int)
            self.df['years_since_renovation'] = np.where(
                self.df['Renovation Year'] > 0,
                current_year - self.df['Renovation Year'],
                0
            )
        
        return self.df
    
    def create_area_features(self):
        """Create area-related features"""
        
        if 'living area' in self.df.columns and 'lot area' in self.df.columns:
            self.df['total_area'] = self.df['living area'] + self.df['lot area']
            self.df['living_to_lot_ratio'] = self.df['living area'] / (self.df['lot area'] + 1)
        
        if 'Area of the house(excluding basement)' in self.df.columns and 'Area of the basement' in self.df.columns:
            self.df['has_basement'] = (self.df['Area of the basement'] > 0).astype(int)
            self.df['basement_ratio'] = self.df['Area of the basement'] / (self.df['living area'] + 1)
        
        # Renovation area features
        if 'living_area_renov' in self.df.columns and 'lot_area_renov' in self.df.columns:
            self.df['total_area_renov'] = self.df['living_area_renov'] + self.df['lot_area_renov']
            self.df['area_change_living'] = self.df['living_area_renov'] - self.df['living area']
            self.df['area_change_lot'] = self.df['lot_area_renov'] - self.df['lot area']
        
        return self.df
    
    def create_room_features(self):
        """Create room-related features"""
        
        if 'number of bedrooms' in self.df.columns and 'number of bathrooms' in self.df.columns:
            self.df['total_rooms'] = self.df['number of bedrooms'] + self.df['number of bathrooms']
            self.df['bed_bath_ratio'] = self.df['number of bedrooms'] / (self.df['number of bathrooms'] + 1)
        
        if 'living area' in self.df.columns and 'number of bedrooms' in self.df.columns:
            self.df['sqft_per_bedroom'] = self.df['living area'] / (self.df['number of bedrooms'] + 1)
        
        if 'living area' in self.df.columns and 'number of bathrooms' in self.df.columns:
            self.df['sqft_per_bathroom'] = self.df['living area'] / (self.df['number of bathrooms'] + 1)
        
        return self.df
    
    def create_location_features(self):
        """Create location-based features"""
        
        if 'Lattitude' in self.df.columns and 'Longitude' in self.df.columns:
            # Distance from city center (example coordinates - adjust based on your city)
            city_center_lat = self.df['Lattitude'].median()
            city_center_long = self.df['Longitude'].median()
            
            self.df['distance_from_center'] = np.sqrt(
                (self.df['Lattitude'] - city_center_lat)**2 + 
                (self.df['Longitude'] - city_center_long)**2
            )
        
        # Airport proximity features
        if 'Distance from the airport' in self.df.columns:
            self.df['near_airport'] = (self.df['Distance from the airport'] < self.df['Distance from the airport'].quantile(0.25)).astype(int)
            self.df['airport_distance_category'] = pd.cut(
                self.df['Distance from the airport'],
                bins=[0, 5, 10, 20, float('inf')],
                labels=['very_close', 'close', 'moderate', 'far']
            )
        
        return self.df
    
    def create_quality_score(self):
        """Create overall quality score"""
        
        if 'grade of the house' in self.df.columns and 'condition of the house' in self.df.columns:
            # Normalize both to 0-1 scale
            grade_norm = (self.df['grade of the house'] - self.df['grade of the house'].min()) / \
                        (self.df['grade of the house'].max() - self.df['grade of the house'].min())
            condition_norm = (self.df['condition of the house'] - self.df['condition of the house'].min()) / \
                            (self.df['condition of the house'].max() - self.df['condition of the house'].min())
            
            self.df['quality_score'] = grade_norm * 0.6 + condition_norm * 0.4
        
        return self.df
    
    def create_amenity_features(self):
        """Create amenity-related features"""
        
        if 'Number of schools nearby' in self.df.columns:
            self.df['has_schools_nearby'] = (self.df['Number of schools nearby'] > 0).astype(int)
            self.df['school_category'] = pd.cut(
                self.df['Number of schools nearby'],
                bins=[-1, 0, 2, 5, float('inf')],
                labels=['none', 'few', 'moderate', 'many']
            )
        
        if 'waterfront present' in self.df.columns:
            self.df['waterfront_premium'] = self.df['waterfront present'].astype(int)
        
        if 'number of views' in self.df.columns:
            self.df['has_view'] = (self.df['number of views'] > 0).astype(int)
            self.df['view_category'] = pd.cut(
                self.df['number of views'],
                bins=[-1, 0, 1, 2, float('inf')],
                labels=['no_view', 'basic', 'good', 'excellent']
            )
        
        return self.df
    
    def create_floor_features(self):
        """Create floor-related features"""
        
        if 'number of floors' in self.df.columns:
            self.df['is_single_floor'] = (self.df['number of floors'] == 1).astype(int)
            self.df['is_multi_floor'] = (self.df['number of floors'] > 1).astype(int)
        
        if 'living area' in self.df.columns and 'number of floors' in self.df.columns:
            self.df['area_per_floor'] = self.df['living area'] / (self.df['number of floors'] + 0.1)
        
        return self.df
    
    def get_engineered_data(self):
        """Return the dataframe with all engineered features"""
        return self.df

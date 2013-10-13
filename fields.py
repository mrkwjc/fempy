# -*- coding: utf-8 -*-
"""
Created on Thu Oct  3 20:05:21 2013

@author: mwojc
"""

import numpy as np
import scipy as sp


class ContinuousField(object):
    """
    Continuous fields on node points
    """
    def __init__(self, domain, field_type, field=None):
        self.domain = domain
        self.field_type = field_type
        if field_type in ['scalar', 'Scalar']:
            shape = (domain.nnode,)
        elif field_type in ['vector', 'Vector']:
            shape = (domain.nnode, domain.ndime)
        elif field_type in ['tensor', 'Tensor']:
            shape = (domain.nnode, domain.ndime, domain.ndime)
        else:
            raise TypeError('Wrong field type: %s' % field_type)

        if field is not None:
            field = np.array(field)
            if field.shape != shape:
                raise ValueError("Wrong field shape. Given %s, needed %s"
                                 % (field.shape, shape))
            self.field = field
        else:
            self.field = np.zeros(shape)

    def __getitem__(self, key):
        try:
            return self.field[key]
        except:
            try:
                return self.field[self.domain.nodes[key]]
            except:
                raise KeyError(key)

    def __setitem__(self, key, value):
        # Check key
        try:
            self.field[key]
        except:
            try:
                key = self.domain.nodes[key]
            except:
                raise KeyError(key)

        # Set value
        try:
            self.field[key] = value
        except:
            try:
                x = self.domain.coors[key]
                self.field[key] = value(x)
            except:
                raise ValueError("Wrong item type: %s" % type(value))


class Domain(object):
    def __init__(self, g, **kwargs):
        self.nnode, self.ndime = coors.shape
        self.coors = coors
        self.nodes = {}
        self.nodes['bottom'] = np.array([0, 2, 3])


if __name__ == '__main__':
    coors = sp.rand(10, 3)
    domain = Domain(coors)
    sfield = ContinuousField(domain, 'scalar')
    vfield = ContinuousField(domain, 'vector')
    tfield = ContinuousField(domain, 'tensor')



            
#            idx = self.domain.nodes[key]
#            if isinstance(value, (int, float, list, tuple, type(np.array))):
#                self.field[idx] = value
#            elif isinstance(value, type(lambda x: x)):
#                x = self.domain.coors[idx]
#                self.field[idx] = value(x)
#            else:
#                
#        except:
#            raise KeyError(key)
